//! Byte strings mapped to values, with fast answers to prefix questions.
//!
//! The trie is a radix tree: each edge holds a run of bytes, so a key costs
//! one node per point where keys branch, not one per byte. Nodes live in an
//! arena. Each records how many keys its subtree holds, so counting the keys
//! under a prefix is one walk down, however many there are.
//!
//! A node fills one cache line: its label, when short, and its value sit in
//! the node itself, so a step down reads the node and its list of children
//! and nothing else. In a trie too large for the cache, each read is a miss.
//!
//! Keys compare byte by byte. UTF-8 keeps code point order under that
//! comparison, so text keys come out in the order Python sorts strings in.
//! The same holds for the generalised UTF-8 that Python's `surrogatepass`
//! error handler writes for lone surrogates.

use std::mem;
use std::ops::Deref;

/// The root's slot. The root holds the empty key, and its label is empty.
const ROOT: usize = 0;

/// Marks the root's missing parent.
const NIL: usize = usize::MAX;

/// The longest label kept inside its node. Longer labels, rare outside the
/// leaves of long keys, cost one more read.
const INLINE: usize = 22;

/// The most children a step down scans in turn. Beyond it, it searches.
const SCAN: usize = 16;

/// The bytes on an edge.
#[derive(Clone, Debug)]
enum Label {
    Inline(u8, [u8; INLINE]),
    Heap(Box<[u8]>),
}

impl Label {
    fn new(bytes: &[u8]) -> Self {
        match u8::try_from(bytes.len()) {
            Ok(length) if bytes.len() <= INLINE => {
                let mut inline = [0; INLINE];
                inline[..bytes.len()].copy_from_slice(bytes);
                Self::Inline(length, inline)
            }
            _ => Self::Heap(bytes.into()),
        }
    }
}

impl Default for Label {
    fn default() -> Self {
        Self::Inline(0, [0; INLINE])
    }
}

impl Deref for Label {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Inline(length, bytes) => &bytes[..usize::from(*length)],
            Self::Heap(bytes) => bytes,
        }
    }
}

#[derive(Clone, Debug)]
#[repr(align(64))]
struct Node<V> {
    /// The bytes on the edge into this node. Empty only at the root.
    label: Label,
    /// The children, sorted by the first byte of their labels, each with
    /// that byte, so a step down reads no other node. A boxed slice, not a
    /// vector, to keep the node in one cache line; children change far
    /// less often than they are read.
    children: Box<[(u8, u32)]>,
    /// Keys in this subtree, this node's own included.
    count: usize,
    /// The value of the key that ends here, if one does.
    value: Option<V>,
}

impl<V> Node<V> {
    fn new(label: Label, count: usize, children: Box<[(u8, u32)]>) -> Self {
        Self {
            label,
            children,
            count,
            value: None,
        }
    }

    /// The index in `children` of the child whose label starts with `byte`,
    /// or where it would go.
    fn search(&self, byte: u8) -> Result<usize, usize> {
        self.children
            .binary_search_by_key(&byte, |&(first, _)| first)
    }

    fn child(&self, byte: u8) -> Option<usize> {
        // Most nodes have a few children, where a scan beats the
        // unpredictable branches of a binary search; the root of a trie of
        // text can have hundreds.
        let index = if self.children.len() <= SCAN {
            self.children.iter().position(|&(first, _)| first == byte)
        } else {
            self.search(byte).ok()
        };
        index.map(|index| self.children[index].1 as usize)
    }

    fn children(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        self.children.iter().map(|&(_, child)| child as usize)
    }
}

/// Byte strings mapped to values, in byte order, that answer questions
/// about prefixes.
///
/// It is a map: each key has one value. Iteration and every result come in
/// byte order, which for UTF-8 keys is code point order. Keys are any byte
/// strings, the empty one included, and take `&str` as well as `&[u8]`.
///
/// ```
/// use aloy_structures_core::trie::Trie;
///
/// let mut codes = Trie::new();
/// codes.insert("+44", "UK");
/// codes.insert("+441481", "Guernsey");
/// codes.insert("+49", "Germany");
///
/// assert_eq!(codes.longest_prefix("+441481720000"), Some((7, &"Guernsey")));
/// assert_eq!(codes.longest_prefix("+442079460000"), Some((3, &"UK")));
/// assert_eq!(codes.count_prefix("+4"), 3);
/// let uk: Vec<_> = codes.values_with_prefix("+44").copied().collect();
/// assert_eq!(uk, ["UK", "Guernsey"]);
/// assert_eq!(codes.remove("+44"), Some("UK"));
/// assert!(!codes.has_prefix("+42"));
/// ```
///
/// | Operation, for a key or prefix of m bytes | Cost |
/// | --- | --- |
/// | `get`, `insert`, `remove`, `contains_key` | O(m) |
/// | `count_prefix`, `has_prefix`, `longest_prefix` | O(m) |
/// | `with_prefix`, `values_with_prefix`, `prefixes_of` | O(m) to start, then O(1) amortised a result |
/// | `len` | O(1) |
/// | `iter`, `values`, `values_unordered`, `clear` | O(n) |
///
/// A step down scans a node's children, or searches them when there are
/// more than 16, out of at most 256.
///
/// # Panics
///
/// Adding a key panics if the trie would need more than 2³² nodes, which
/// is more than any machine's memory holds.
#[derive(Clone, Debug)]
pub struct Trie<V> {
    nodes: Vec<Node<V>>,
    free: Vec<usize>,
}

impl<V> Default for Trie<V> {
    fn default() -> Self {
        Self {
            nodes: vec![Node::new(Label::default(), 0, Box::default())],
            free: Vec::new(),
        }
    }
}

/// The length of the longest common prefix of two byte strings.
fn common_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<V> Trie<V> {
    /// An empty trie.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of keys.
    pub fn len(&self) -> usize {
        self.nodes[ROOT].count
    }

    /// Whether there are no keys.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The value of a key.
    pub fn get(&self, key: impl AsRef<[u8]>) -> Option<&V> {
        self.nodes[self.find(key.as_ref())?].value.as_ref()
    }

    /// The value of a key, to change in place.
    pub fn get_mut(&mut self, key: impl AsRef<[u8]>) -> Option<&mut V> {
        let node = self.find(key.as_ref())?;
        self.nodes[node].value.as_mut()
    }

    /// Whether a key is present.
    pub fn contains_key(&self, key: impl AsRef<[u8]>) -> bool {
        self.get(key).is_some()
    }

    /// Sets a key's value and returns the value it replaces, if any.
    pub fn insert(&mut self, key: impl AsRef<[u8]>, value: V) -> Option<V> {
        let key = key.as_ref();
        if let Some(slot) = self.get_mut(key) {
            return Some(mem::replace(slot, value));
        }
        let node = self.insert_new(key);
        self.nodes[node].value = Some(value);
        None
    }

    /// The value of a key, made with `make` and inserted first if the key is
    /// absent, and whether it was inserted.
    pub fn get_or_insert_with(
        &mut self,
        key: impl AsRef<[u8]>,
        make: impl FnOnce() -> V,
    ) -> (&mut V, bool) {
        let key = key.as_ref();
        let (node, inserted) = match self.find(key) {
            Some(node) if self.nodes[node].value.is_some() => (node, false),
            _ => {
                // Made before the trie changes, so a panic leaves it whole.
                let value = make();
                let node = self.insert_new(key);
                self.nodes[node].value = Some(value);
                (node, true)
            }
        };
        let value = self.nodes[node]
            .value
            .as_mut()
            .expect("the key was just found");
        (value, inserted)
    }

    /// Removes a key and returns its value, if it was present.
    pub fn remove(&mut self, key: impl AsRef<[u8]>) -> Option<V> {
        let key = key.as_ref();
        let found = self.find(key)?;
        let value = self.nodes[found].value.take()?;
        // A second walk, now that the key is known to be present: every
        // node on its path loses one key.
        let (mut parent, mut node, mut rest) = (NIL, ROOT, key);
        loop {
            self.nodes[node].count -= 1;
            let Some(&byte) = rest.first() else { break };
            let child = self.nodes[node]
                .child(byte)
                .expect("the key's path is whole");
            rest = &rest[self.nodes[child].label.len()..];
            (parent, node) = (node, child);
        }
        debug_assert_eq!(node, found);
        if node != ROOT {
            match self.nodes[node].children.len() {
                0 => {
                    let byte = self.nodes[node].label[0];
                    self.detach(parent, byte);
                    self.release(node);
                    if parent != ROOT
                        && self.nodes[parent].value.is_none()
                        && self.nodes[parent].children.len() == 1
                    {
                        self.merge_with_child(parent);
                    }
                }
                1 => self.merge_with_child(node),
                _ => {}
            }
        }
        Some(value)
    }

    /// Removes the last key in order and returns it with its value.
    pub fn pop_last(&mut self) -> Option<(Vec<u8>, V)> {
        if self.is_empty() {
            return None;
        }
        // The last key is a key's own extension, so it lies at the end of
        // the path that always takes the last child.
        let (mut node, mut key) = (ROOT, Vec::new());
        while let Some(child) = self.nodes[node].children().next_back() {
            key.extend_from_slice(&self.nodes[child].label);
            node = child;
        }
        let value = self.remove(&key).expect("the last key is present");
        Some((key, value))
    }

    /// Removes every key and returns the values, in no particular order.
    pub fn clear(&mut self) -> Vec<V> {
        let values = self.nodes.drain(..).filter_map(|node| node.value).collect();
        *self = Self::default();
        values
    }

    /// The number of keys that start with `prefix`.
    pub fn count_prefix(&self, prefix: impl AsRef<[u8]>) -> usize {
        self.find_prefix(prefix.as_ref())
            .map_or(0, |(node, _)| self.nodes[node].count)
    }

    /// Whether any key starts with `prefix`.
    pub fn has_prefix(&self, prefix: impl AsRef<[u8]>) -> bool {
        self.count_prefix(prefix) > 0
    }

    /// The longest key that starts `text`, as its length in bytes, with its
    /// value. The key is `&text[..length]`.
    pub fn longest_prefix(&self, text: impl AsRef<[u8]>) -> Option<(usize, &V)> {
        self.prefixes_of(text.as_ref()).last()
    }

    /// Every key that starts `text`, shortest first, as its length in
    /// bytes, with its value. The keys are `&text[..length]`.
    pub fn prefixes_of<'a, 't, T>(&'a self, text: &'t T) -> PrefixesOf<'a, 't, V>
    where
        T: AsRef<[u8]> + ?Sized,
    {
        PrefixesOf {
            trie: self,
            next: Some(ROOT),
            depth: 0,
            text: text.as_ref(),
        }
    }

    /// Every key in order, with its value.
    pub fn iter(&self) -> Iter<'_, V> {
        self.with_prefix(b"")
    }

    /// Every value, in the order of the keys.
    pub fn values(&self) -> Values<'_, V> {
        self.values_with_prefix(b"")
    }

    /// Every value, in no particular order, without the cost of ordering.
    pub fn values_unordered(&self) -> impl Iterator<Item = &V> {
        self.nodes.iter().filter_map(|node| node.value.as_ref())
    }

    /// The keys that start with `prefix`, in order, with their values.
    pub fn with_prefix(&self, prefix: impl AsRef<[u8]>) -> Iter<'_, V> {
        let prefix = prefix.as_ref();
        match self.find_prefix(prefix) {
            Some((node, before)) => Iter {
                trie: self,
                stack: vec![(node, before)],
                key: prefix[..before].to_vec(),
            },
            None => Iter {
                trie: self,
                stack: Vec::new(),
                key: Vec::new(),
            },
        }
    }

    /// The values of the keys that start with `prefix`, in the order of the
    /// keys, without building the keys.
    pub fn values_with_prefix(&self, prefix: impl AsRef<[u8]>) -> Values<'_, V> {
        Values {
            trie: self,
            stack: self
                .find_prefix(prefix.as_ref())
                .map(|(node, _)| node)
                .into_iter()
                .collect(),
        }
    }

    /// The node whose path spells `key`, whether or not it holds a value.
    fn find(&self, key: &[u8]) -> Option<usize> {
        let (mut node, mut rest) = (ROOT, key);
        while let Some(&byte) = rest.first() {
            let child = self.nodes[node].child(byte)?;
            rest = rest.strip_prefix(&*self.nodes[child].label)?;
            node = child;
        }
        Some(node)
    }

    /// The highest node whose subtree holds exactly the keys that start with
    /// `prefix`, with the number of bytes of `prefix` above its label.
    fn find_prefix(&self, prefix: &[u8]) -> Option<(usize, usize)> {
        let (mut node, mut rest) = (ROOT, prefix);
        while let Some(&byte) = rest.first() {
            let child = self.nodes[node].child(byte)?;
            let label = &*self.nodes[child].label;
            if label.starts_with(rest) {
                return Some((child, prefix.len() - rest.len()));
            }
            rest = rest.strip_prefix(label)?;
            node = child;
        }
        Some((node, prefix.len()))
    }

    /// Makes the path for a key that is absent, counting it on every node
    /// along the way, and returns the node where it ends, which holds no
    /// value yet.
    fn insert_new(&mut self, key: &[u8]) -> usize {
        let (mut node, mut rest) = (ROOT, key);
        loop {
            self.nodes[node].count += 1;
            let Some(&byte) = rest.first() else {
                return node;
            };
            let Some(child) = self.nodes[node].child(byte) else {
                let leaf = self.claim(Node::new(Label::new(rest), 1, Box::default()));
                let index = self.nodes[node]
                    .search(byte)
                    .expect_err("no child starts with this byte");
                let mut children = mem::take(&mut self.nodes[node].children).into_vec();
                children.insert(index, (byte, Self::id(leaf)));
                self.nodes[node].children = children.into_boxed_slice();
                return leaf;
            };
            let label = &*self.nodes[child].label;
            let common = common_len(label, rest);
            if common < label.len() {
                // The key leaves the edge partway: split it there, with the
                // new node in the child's place.
                let head = Label::new(&label[..common]);
                let tail = Label::new(&label[common..]);
                let count = self.nodes[child].count;
                let below = Box::new([(tail[0], Self::id(child))]);
                let middle = self.claim(Node::new(head, count, below));
                self.nodes[child].label = tail;
                let index = self.nodes[node]
                    .search(byte)
                    .expect("a child starts with this byte");
                self.nodes[node].children[index].1 = Self::id(middle);
                node = middle;
            } else {
                node = child;
            }
            rest = &rest[common..];
        }
    }

    /// A node's slot as a child list stores it.
    fn id(slot: usize) -> u32 {
        u32::try_from(slot).expect("a trie holds fewer than 2^32 nodes")
    }

    /// Takes a free slot, or a new one, for a node.
    fn claim(&mut self, node: Node<V>) -> usize {
        match self.free.pop() {
            Some(slot) => {
                self.nodes[slot] = node;
                slot
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        }
    }

    /// Frees a node's slot, keeping no memory for it.
    fn release(&mut self, slot: usize) {
        debug_assert!(self.nodes[slot].value.is_none());
        self.nodes[slot] = Node::new(Label::default(), 0, Box::default());
        self.free.push(slot);
    }

    fn detach(&mut self, node: usize, byte: u8) {
        let index = self.nodes[node]
            .search(byte)
            .expect("a child starts with this byte");
        let mut children = mem::take(&mut self.nodes[node].children).into_vec();
        children.remove(index);
        self.nodes[node].children = children.into_boxed_slice();
    }

    /// Joins a node that holds no value with its only child, so that every
    /// node other than the root holds a value or branches.
    fn merge_with_child(&mut self, node: usize) {
        debug_assert!(self.nodes[node].value.is_none());
        let child = self.nodes[node].children[0].1 as usize;
        let taken = mem::replace(
            &mut self.nodes[child],
            Node::new(Label::default(), 0, Box::default()),
        );
        let mut label = self.nodes[node].label.to_vec();
        label.extend_from_slice(&taken.label);
        let merged = &mut self.nodes[node];
        merged.label = Label::new(&label);
        merged.children = taken.children;
        merged.value = taken.value;
        self.free.push(child);
    }
}

impl<'a, V> IntoIterator for &'a Trie<V> {
    type Item = (Vec<u8>, &'a V);
    type IntoIter = Iter<'a, V>;

    fn into_iter(self) -> Iter<'a, V> {
        self.iter()
    }
}

/// Keys with their values, in order: from [`Trie::iter`] and
/// [`Trie::with_prefix`].
#[derive(Debug)]
pub struct Iter<'a, V> {
    trie: &'a Trie<V>,
    /// Nodes still to visit, the next on top, each with the length of the
    /// key above its label.
    stack: Vec<(usize, usize)>,
    key: Vec<u8>,
}

impl<'a, V> Iterator for Iter<'a, V> {
    type Item = (Vec<u8>, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        // A key comes before its extensions, and children are in byte
        // order, so a preorder walk gives the keys in order.
        let trie = self.trie;
        while let Some((node, before)) = self.stack.pop() {
            let at = &trie.nodes[node];
            self.key.truncate(before);
            self.key.extend_from_slice(&at.label);
            let length = self.key.len();
            self.stack
                .extend(at.children().rev().map(|child| (child, length)));
            if let Some(value) = &at.value {
                return Some((self.key.clone(), value));
            }
        }
        None
    }
}

/// Values in the order of their keys: from [`Trie::values`] and
/// [`Trie::values_with_prefix`].
#[derive(Debug)]
pub struct Values<'a, V> {
    trie: &'a Trie<V>,
    stack: Vec<usize>,
}

impl<'a, V> Iterator for Values<'a, V> {
    type Item = &'a V;

    fn next(&mut self) -> Option<&'a V> {
        let trie = self.trie;
        while let Some(node) = self.stack.pop() {
            let at = &trie.nodes[node];
            self.stack.extend(at.children().rev());
            if let Some(value) = &at.value {
                return Some(value);
            }
        }
        None
    }
}

/// The keys that start a text, shortest first, as their lengths with their
/// values: from [`Trie::prefixes_of`].
#[derive(Debug)]
pub struct PrefixesOf<'a, 't, V> {
    trie: &'a Trie<V>,
    /// The next node on the text's path, if the path goes on.
    next: Option<usize>,
    /// The length of the key at `next`.
    depth: usize,
    text: &'t [u8],
}

impl<'a, V> Iterator for PrefixesOf<'a, '_, V> {
    type Item = (usize, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        let trie = self.trie;
        while let Some(node) = self.next.take() {
            let depth = self.depth;
            let rest = &self.text[depth..];
            if let Some(&byte) = rest.first()
                && let Some(child) = trie.nodes[node].child(byte)
                && rest.starts_with(&trie.nodes[child].label)
            {
                self.next = Some(child);
                self.depth += trie.nodes[child].label.len();
            }
            if let Some(value) = &trie.nodes[node].value {
                return Some((depth, value));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;
    use proptest::test_runner::{Config, RngSeed};

    use super::{Label, NIL, Node, ROOT, Trie};

    /// Checks every rule the trie keeps, and that it holds the model's keys.
    fn check<V: PartialEq + std::fmt::Debug>(trie: &Trie<V>, model: &BTreeMap<Vec<u8>, V>) {
        assert!(trie.nodes[ROOT].label.is_empty());
        let mut seen = vec![false; trie.nodes.len()];
        let mut stack = vec![(ROOT, NIL)];
        while let Some((node, parent)) = stack.pop() {
            assert!(!seen[node], "node {node} is reachable twice");
            seen[node] = true;
            let at = &trie.nodes[node];
            if node != ROOT {
                assert!(!at.label.is_empty(), "node {node} has an empty label");
                assert!(
                    at.value.is_some() || at.children.len() >= 2,
                    "node {node} under {parent} neither holds a value nor branches"
                );
            }
            let mut count = usize::from(at.value.is_some());
            for pair in at.children.windows(2) {
                assert!(
                    pair[0].0 < pair[1].0,
                    "node {node}'s children are out of order"
                );
            }
            for &(byte, child) in &at.children {
                let child = child as usize;
                assert_eq!(trie.nodes[child].label[0], byte);
                count += trie.nodes[child].count;
                stack.push((child, node));
            }
            assert_eq!(at.count, count, "node {node} miscounts its keys");
        }
        for &slot in &trie.free {
            assert!(!seen[slot], "free slot {slot} is in use");
            assert!(trie.nodes[slot].value.is_none());
            seen[slot] = true;
        }
        assert!(seen.iter().all(|&s| s), "a slot is neither used nor free");
        let listed: Vec<(Vec<u8>, &V)> = trie.iter().collect();
        let expected: Vec<(Vec<u8>, &V)> = model.iter().map(|(k, v)| (k.clone(), v)).collect();
        assert_eq!(listed, expected);
        assert_eq!(trie.len(), model.len());
    }

    #[test]
    fn a_node_fills_one_cache_line() {
        // Two pointers, as the binding stores a key and a value.
        assert_eq!(size_of::<Node<(Box<u8>, Box<u8>)>>(), 64);
        assert_eq!(size_of::<Label>(), 24);
    }

    #[test]
    fn splits_and_merges_edges() {
        let mut trie = Trie::new();
        let mut model = BTreeMap::new();
        for (key, value) in [
            ("polygon", 1),
            ("poll", 2),
            ("polyline", 3),
            ("", 4),
            ("p", 5),
        ] {
            trie.insert(key, value);
            model.insert(key.as_bytes().to_vec(), value);
            check(&trie, &model);
        }
        for key in ["poll", "p", "polygon", "", "polyline"] {
            assert_eq!(trie.remove(key), model.remove(key.as_bytes()));
            check(&trie, &model);
        }
        assert_eq!(trie.nodes[ROOT].children.len(), 0);
    }

    #[test]
    fn a_node_with_many_children_finds_each() {
        // Past SCAN children a step down searches, so fill the root with
        // every byte, in an order that is neither sorted nor reversed.
        let mut trie = Trie::new();
        let mut model = BTreeMap::new();
        for step in 0..=255_u8 {
            let byte = step.wrapping_mul(167);
            trie.insert([byte], u32::from(byte));
            trie.insert([byte, byte], u32::from(byte) + 256);
            model.insert(vec![byte], u32::from(byte));
            model.insert(vec![byte, byte], u32::from(byte) + 256);
        }
        check(&trie, &model);
        for byte in 0..=255_u8 {
            assert_eq!(trie.get([byte]), Some(&u32::from(byte)));
            assert_eq!(
                trie.longest_prefix([byte, byte, 0]),
                Some((2, &(u32::from(byte) + 256)))
            );
            assert_eq!(trie.count_prefix([byte]), 2);
        }
        for byte in (0..=255_u8).step_by(3) {
            assert_eq!(trie.remove([byte]), model.remove(&vec![byte]));
        }
        check(&trie, &model);
    }

    #[test]
    fn prefix_questions_stop_inside_an_edge() {
        let mut trie = Trie::new();
        trie.insert("interval", 1);
        trie.insert("intern", 2);
        assert_eq!(trie.count_prefix("inte"), 2);
        assert_eq!(trie.count_prefix("interv"), 1);
        assert_eq!(trie.count_prefix("intervals"), 0);
        let keys: Vec<Vec<u8>> = trie.with_prefix("interv").map(|(k, _)| k).collect();
        assert_eq!(keys, [b"interval".to_vec()]);
        assert_eq!(trie.longest_prefix("interns"), Some((6, &2)));
        assert_eq!(trie.longest_prefix("inter"), None);
    }

    #[test]
    fn a_removed_slot_is_reused() {
        let mut trie = Trie::new();
        trie.insert("ab", 1);
        trie.insert("ac", 2);
        let slots = trie.nodes.len();
        trie.remove("ac");
        trie.insert("ad", 3);
        assert_eq!(trie.nodes.len(), slots);
    }

    #[test]
    fn get_or_insert_with_inserts_once() {
        let mut trie = Trie::new();
        assert_eq!(trie.get_or_insert_with("a", || 1), (&mut 1, true));
        assert_eq!(trie.get_or_insert_with("a", || 2), (&mut 1, false));
        assert_eq!(trie.len(), 1);
    }

    #[derive(Clone, Debug)]
    enum Op {
        Insert(Vec<u8>, u8),
        Remove(Vec<u8>),
        PopLast,
        Clear,
    }

    fn key() -> impl Strategy<Value = Vec<u8>> {
        // Three bytes, so that keys often share prefixes and edges split.
        prop::collection::vec(prop::sample::select(vec![b'a', b'b', 0xFF]), 0..6)
    }

    fn op() -> impl Strategy<Value = Op> {
        prop_oneof![
            10 => (key(), any::<u8>()).prop_map(|(k, v)| Op::Insert(k, v)),
            8 => key().prop_map(Op::Remove),
            1 => Just(Op::PopLast),
            1 => Just(Op::Clear),
        ]
    }

    proptest! {
        #![proptest_config(Config {
            cases: 300,
            rng_seed: RngSeed::Fixed(0x7121_e000),
            failure_persistence: None,
            ..Config::default()
        })]

        #[test]
        fn stays_valid_through_any_inserts_and_removals(ops in prop::collection::vec(op(), 0..60)) {
            let mut trie = Trie::new();
            let mut model = BTreeMap::new();
            for op in ops {
                match op {
                    Op::Insert(key, value) => {
                        prop_assert_eq!(trie.insert(&key, value), model.insert(key, value));
                    }
                    Op::Remove(key) => {
                        prop_assert_eq!(trie.remove(&key), model.remove(&key));
                    }
                    Op::PopLast => {
                        prop_assert_eq!(trie.pop_last(), model.pop_last());
                    }
                    Op::Clear => {
                        let mut values = trie.clear();
                        values.sort_unstable();
                        let mut expected: Vec<u8> = model.values().copied().collect();
                        expected.sort_unstable();
                        prop_assert_eq!(values, expected);
                        model.clear();
                    }
                }
                check(&trie, &model);
            }
        }
    }
}
