//! Ranges with values, and fast answers to what overlaps a range or covers
//! a point.
//!
//! The tree is an AVL tree held in an arena, keyed by start, then end, then
//! the order entries were added, so equal ranges keep their order. Each
//! node records the largest end in its subtree, so a query skips every
//! subtree that ends before the query starts.
//!
//! A query visits a node only if its subtree holds a result or straddles
//! the end of the query. Results that are neighbours by start share their
//! paths, so they cost O(log n + k); k results scattered among entries that
//! do not match have k separate paths, so O(k log n) at worst.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

/// Marks a missing child.
const NIL: usize = usize::MAX;

/// The error for a range whose start is not below its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmptyRange;

impl fmt::Display for EmptyRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "a range must start below its end, because an empty or reversed range holds no point",
        )
    }
}

impl Error for EmptyRange {}

/// A half-open range, from `start` up to but not including `end`. It is
/// never empty, so no method of the tree has to refuse one.
///
/// ```
/// use aloy_structures_core::interval_tree::Span;
///
/// let morning = Span::new(540, 630).unwrap();
/// assert!(morning.contains(540));
/// assert!(!morning.contains(630));
/// assert!(!morning.overlaps(Span::new(630, 700).unwrap()));
/// assert!(Span::new(630, 630).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span<C> {
    start: C,
    end: C,
}

impl<C: Ord + Copy> Span<C> {
    /// Makes a range, or fails if `start` is not below `end`.
    pub fn new(start: C, end: C) -> Result<Self, EmptyRange> {
        if start < end {
            Ok(Self { start, end })
        } else {
            Err(EmptyRange)
        }
    }

    /// The first point inside the range.
    pub fn start(self) -> C {
        self.start
    }

    /// The first point past the range.
    pub fn end(self) -> C {
        self.end
    }

    /// Whether the range covers a point.
    pub fn contains(self, point: C) -> bool {
        self.start <= point && point < self.end
    }

    /// Whether two ranges share a point.
    pub fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    /// Orders by start, then end.
    fn order(self, other: Self) -> Ordering {
        self.start
            .cmp(&other.start)
            .then_with(|| self.end.cmp(&other.end))
    }
}

/// Names one entry until it is removed. A removed entry's id is reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EntryId(usize);

/// An entry, borrowed from the tree.
#[derive(Debug)]
pub struct Entry<'a, C, V> {
    /// Names the entry, for [`IntervalTree::remove`].
    pub id: EntryId,
    /// The entry's range.
    pub span: Span<C>,
    /// The entry's value.
    pub value: &'a V,
}

#[derive(Clone, Debug)]
struct Node<C> {
    span: Span<C>,
    /// When the entry was added. Orders entries on equal ranges.
    seq: u64,
    /// The largest end in this node's subtree.
    max_end: C,
    left: usize,
    right: usize,
    /// The longest path down from here, counting this node.
    height: u8,
}

/// Ranges, each with a value, that answer what overlaps a range or covers
/// a point.
///
/// Entries may overlap, and one range may hold several values. Every
/// result, and iteration, comes in order of start, then end, then the order
/// entries were added. Values are never compared or inspected; a caller
/// that removes by value finds the entry with [`exactly`](Self::exactly).
///
/// ```
/// use aloy_structures_core::interval_tree::{IntervalTree, Span};
///
/// let span = |start, end| Span::new(start, end).unwrap();
/// let mut bookings = IntervalTree::new();
/// bookings.insert(span(540, 630), "planning");
/// let review = bookings.insert(span(780, 840), "review");
///
/// let clashes: Vec<_> = bookings.overlapping(span(600, 660)).map(|e| *e.value).collect();
/// assert_eq!(clashes, ["planning"]);
/// assert!(!bookings.overlaps(span(630, 780)));
/// assert_eq!(
///     bookings.gaps(span(480, 1080)),
///     [span(480, 540), span(630, 780), span(840, 1080)]
/// );
/// assert_eq!(bookings.remove(review), "review");
/// ```
///
/// | Operation | Cost |
/// | --- | --- |
/// | `insert`, `remove`, `overlaps` | O(log n) |
/// | `overlapping`, `at`, `gaps` | O(log n + k) for k results that are neighbours by start, O(k log n) at worst |
/// | `exactly` | O(log n + m) for m entries on the range |
/// | `len`, `get` | O(1) |
/// | `iter`, `clear` | O(n) |
#[derive(Clone, Debug)]
pub struct IntervalTree<C, V> {
    nodes: Vec<Node<C>>,
    /// Each slot's value, or `None` for a slot that is free.
    values: Vec<Option<V>>,
    free: Vec<usize>,
    root: usize,
    len: usize,
    next_seq: u64,
}

impl<C, V> Default for IntervalTree<C, V> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            values: Vec::new(),
            free: Vec::new(),
            root: NIL,
            len: 0,
            next_seq: 0,
        }
    }
}

impl<C: Ord + Copy, V> IntervalTree<C, V> {
    /// An empty tree.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no entries.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Adds an entry, after any already on the same range, and returns its id.
    pub fn insert(&mut self, span: Span<C>, value: V) -> EntryId {
        let node = Node {
            span,
            seq: self.next_seq,
            max_end: span.end,
            left: NIL,
            right: NIL,
            height: 1,
        };
        self.next_seq += 1;
        let id = match self.free.pop() {
            Some(id) => {
                self.nodes[id] = node;
                self.values[id] = Some(value);
                id
            }
            None => {
                self.nodes.push(node);
                self.values.push(Some(value));
                self.nodes.len() - 1
            }
        };
        self.root = self.insert_under(self.root, id);
        self.len += 1;
        EntryId(id)
    }

    /// Removes an entry and returns its value.
    ///
    /// # Panics
    ///
    /// If the id names no entry, because that entry was removed already.
    /// An id from another tree may name a different entry here.
    pub fn remove(&mut self, id: EntryId) -> V {
        let value = self
            .values
            .get_mut(id.0)
            .and_then(Option::take)
            .expect("the id names an entry in this tree");
        self.root = self.remove_under(self.root, id.0);
        self.free.push(id.0);
        self.len -= 1;
        value
    }

    /// The entry an id names, or `None` if it was removed.
    pub fn get(&self, id: EntryId) -> Option<Entry<'_, C, V>> {
        let value = self.values.get(id.0)?.as_ref()?;
        Some(Entry {
            id,
            span: self.nodes[id.0].span,
            value,
        })
    }

    /// Removes every entry and returns their values, in no particular order.
    pub fn clear(&mut self) -> Vec<V> {
        let values = self.values.drain(..).flatten().collect();
        *self = Self::default();
        values
    }

    /// Every value, in no particular order, without the cost of ordering.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.values.iter().flatten()
    }

    /// Every entry, in order.
    pub fn iter(&self) -> Iter<'_, C, V> {
        let mut iter = Iter {
            tree: self,
            stack: self.stack(),
        };
        iter.push_left(self.root);
        iter
    }

    /// The entries on exactly this range, in the order they were added.
    pub fn exactly(&self, span: Span<C>) -> impl Iterator<Item = Entry<'_, C, V>> {
        let mut iter = Iter {
            tree: self,
            stack: self.stack(),
        };
        // The path to the first entry on the range or after it. Popping then
        // walks forward in order from there.
        let mut at = self.root;
        while at != NIL {
            let node = &self.nodes[at];
            if node.span.order(span) == Ordering::Less {
                at = node.right;
            } else {
                iter.stack.push(at);
                at = node.left;
            }
        }
        iter.take_while(move |entry| entry.span == span)
    }

    /// The entries that share a point with a range, in order.
    pub fn overlapping(&self, span: Span<C>) -> Overlapping<'_, C, V> {
        Overlapping::new(self, span.start, span.end, false)
    }

    /// The entries that cover a point, in order.
    pub fn at(&self, point: C) -> Overlapping<'_, C, V> {
        Overlapping::new(self, point, point, true)
    }

    /// Whether any entry shares a point with a range.
    pub fn overlaps(&self, span: Span<C>) -> bool {
        // The search stops at the first result, or at the first node that
        // starts too late; either is found within O(log n) nodes.
        self.overlapping(span).next().is_some()
    }

    /// The ranges inside a window that no entry covers, in order, each as
    /// wide as it can be.
    pub fn gaps(&self, window: Span<C>) -> Vec<Span<C>> {
        let mut gaps = Vec::new();
        // Everything before `covered` is inside an entry or before the window.
        let mut covered = window.start;
        for entry in self.overlapping(window) {
            if entry.span.start > covered {
                gaps.push(Span {
                    start: covered,
                    end: entry.span.start,
                });
            }
            if entry.span.end > covered {
                covered = entry.span.end;
                if covered >= window.end {
                    return gaps;
                }
            }
        }
        gaps.push(Span {
            start: covered,
            end: window.end,
        });
        gaps
    }

    fn entry(&self, at: usize) -> Entry<'_, C, V> {
        Entry {
            id: EntryId(at),
            span: self.nodes[at].span,
            value: self.values[at]
                .as_ref()
                .expect("a node in the tree holds a value"),
        }
    }

    /// Orders two nodes by start, then end, then the order they were added.
    fn order(&self, a: usize, b: usize) -> Ordering {
        let (a, b) = (&self.nodes[a], &self.nodes[b]);
        a.span.order(b.span).then(a.seq.cmp(&b.seq))
    }

    /// An empty stack for a walk down the tree. A walk's stack never holds
    /// more nodes than the tree is tall, so one allocation serves it, where
    /// growing from empty would take several on every query.
    fn stack(&self) -> Vec<usize> {
        Vec::with_capacity(self.height(self.root).into())
    }

    fn height(&self, at: usize) -> u8 {
        if at == NIL { 0 } else { self.nodes[at].height }
    }

    /// Recomputes a node's height and largest end from its children's.
    fn update(&mut self, at: usize) {
        let (left, right) = (self.nodes[at].left, self.nodes[at].right);
        let mut max_end = self.nodes[at].span.end;
        for child in [left, right] {
            if child != NIL && self.nodes[child].max_end > max_end {
                max_end = self.nodes[child].max_end;
            }
        }
        let height = 1 + self.height(left).max(self.height(right));
        let node = &mut self.nodes[at];
        node.max_end = max_end;
        node.height = height;
    }

    /// Lifts a node's left child above it, and returns the child.
    fn rotate_right(&mut self, at: usize) -> usize {
        let left = self.nodes[at].left;
        self.nodes[at].left = self.nodes[left].right;
        self.nodes[left].right = at;
        self.update(at);
        self.update(left);
        left
    }

    /// Lifts a node's right child above it, and returns the child.
    fn rotate_left(&mut self, at: usize) -> usize {
        let right = self.nodes[at].right;
        self.nodes[at].right = self.nodes[right].left;
        self.nodes[right].left = at;
        self.update(at);
        self.update(right);
        right
    }

    /// Updates a node whose children changed, rotating if one side has
    /// grown two taller than the other, and returns the subtree's new root.
    fn rebalance(&mut self, at: usize) -> usize {
        self.update(at);
        let (left, right) = (self.nodes[at].left, self.nodes[at].right);
        let (left_height, right_height) = (self.height(left), self.height(right));
        if left_height > right_height + 1 {
            if self.height(self.nodes[left].left) < self.height(self.nodes[left].right) {
                let lifted = self.rotate_left(left);
                self.nodes[at].left = lifted;
            }
            self.rotate_right(at)
        } else if right_height > left_height + 1 {
            if self.height(self.nodes[right].right) < self.height(self.nodes[right].left) {
                let lifted = self.rotate_right(right);
                self.nodes[at].right = lifted;
            }
            self.rotate_left(at)
        } else {
            at
        }
    }

    /// Puts a new node into a subtree, and returns the subtree's new root.
    fn insert_under(&mut self, at: usize, id: usize) -> usize {
        if at == NIL {
            return id;
        }
        if self.order(id, at) == Ordering::Less {
            let left = self.insert_under(self.nodes[at].left, id);
            self.nodes[at].left = left;
        } else {
            let right = self.insert_under(self.nodes[at].right, id);
            self.nodes[at].right = right;
        }
        self.rebalance(at)
    }

    /// Takes a node out of a subtree, and returns the subtree's new root.
    fn remove_under(&mut self, at: usize, id: usize) -> usize {
        debug_assert_ne!(at, NIL, "an entry in the tree is found by its key");
        match self.order(id, at) {
            Ordering::Less => {
                let left = self.remove_under(self.nodes[at].left, id);
                self.nodes[at].left = left;
            }
            Ordering::Greater => {
                let right = self.remove_under(self.nodes[at].right, id);
                self.nodes[at].right = right;
            }
            Ordering::Equal => {
                let (left, right) = (self.nodes[at].left, self.nodes[at].right);
                if left == NIL {
                    return right;
                }
                if right == NIL {
                    return left;
                }
                // The next node in order takes this one's place. Nodes move
                // rather than swap contents, so every other id stays valid.
                let (rest, next) = self.take_first(right);
                self.nodes[next].left = left;
                self.nodes[next].right = rest;
                return self.rebalance(next);
            }
        }
        self.rebalance(at)
    }

    /// Detaches the first node of a subtree, and returns the rest of the
    /// subtree and that node.
    fn take_first(&mut self, at: usize) -> (usize, usize) {
        let left = self.nodes[at].left;
        if left == NIL {
            return (self.nodes[at].right, at);
        }
        let (rest, first) = self.take_first(left);
        self.nodes[at].left = rest;
        (self.rebalance(at), first)
    }
}

impl<'a, C: Ord + Copy, V> IntoIterator for &'a IntervalTree<C, V> {
    type Item = Entry<'a, C, V>;
    type IntoIter = Iter<'a, C, V>;

    fn into_iter(self) -> Iter<'a, C, V> {
        self.iter()
    }
}

/// Entries in order, from [`IntervalTree::iter`].
#[derive(Debug)]
pub struct Iter<'a, C, V> {
    tree: &'a IntervalTree<C, V>,
    /// Nodes still to give, the next on top. Each one's right subtree is
    /// still to visit.
    stack: Vec<usize>,
}

impl<C, V> Iter<'_, C, V> {
    fn push_left(&mut self, mut at: usize) {
        while at != NIL {
            self.stack.push(at);
            at = self.tree.nodes[at].left;
        }
    }
}

impl<'a, C: Ord + Copy, V> Iterator for Iter<'a, C, V> {
    type Item = Entry<'a, C, V>;

    fn next(&mut self) -> Option<Entry<'a, C, V>> {
        let at = self.stack.pop()?;
        self.push_left(self.tree.nodes[at].right);
        Some(self.tree.entry(at))
    }
}

/// The entries that overlap a range or cover a point, in order, from
/// [`IntervalTree::overlapping`] and [`IntervalTree::at`].
#[derive(Debug)]
pub struct Overlapping<'a, C, V> {
    tree: &'a IntervalTree<C, V>,
    /// Nodes still to consider, the next on top. Each one's right subtree
    /// is still to visit.
    stack: Vec<usize>,
    /// A result ends after this.
    after: C,
    /// A result starts before this, or at it when `inclusive`.
    before: C,
    inclusive: bool,
}

impl<'a, C: Ord + Copy, V> Overlapping<'a, C, V> {
    fn new(tree: &'a IntervalTree<C, V>, after: C, before: C, inclusive: bool) -> Self {
        let mut overlapping = Self {
            tree,
            stack: tree.stack(),
            after,
            before,
            inclusive,
        };
        overlapping.push_left(tree.root);
        overlapping
    }

    /// Walks down the left edge of a subtree, stopping where a subtree ends
    /// too early to hold a result.
    fn push_left(&mut self, mut at: usize) {
        while at != NIL && self.tree.nodes[at].max_end > self.after {
            self.stack.push(at);
            at = self.tree.nodes[at].left;
        }
    }

    fn starts_soon_enough(&self, start: C) -> bool {
        if self.inclusive {
            start <= self.before
        } else {
            start < self.before
        }
    }
}

impl<'a, C: Ord + Copy, V> Iterator for Overlapping<'a, C, V> {
    type Item = Entry<'a, C, V>;

    fn next(&mut self) -> Option<Entry<'a, C, V>> {
        while let Some(at) = self.stack.pop() {
            let node = &self.tree.nodes[at];
            if !self.starts_soon_enough(node.span.start) {
                // Everything still to visit comes after this node in order,
                // so it starts too late as well.
                self.stack.clear();
                return None;
            }
            let (right, end) = (node.right, node.span.end);
            self.push_left(right);
            if end > self.after {
                return Some(self.tree.entry(at));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::Number;

    fn span(start: i64, end: i64) -> Span<i64> {
        Span::new(start, end).unwrap()
    }

    impl<C: Ord + Copy + fmt::Debug, V> IntervalTree<C, V> {
        /// Checks the order, balance, heights, largest ends and slots.
        fn check(&self) {
            let count = self.check_under(self.root, None, None);
            assert_eq!(count, self.len, "every entry is in the tree once");
            let live = self.values.iter().filter(|v| v.is_some()).count();
            assert_eq!(live, self.len, "every live slot is an entry");
            for &id in &self.free {
                assert!(self.values[id].is_none(), "a free slot holds no value");
            }
        }

        /// Checks a subtree whose nodes lie strictly between two others in
        /// order, and returns how many nodes it holds.
        fn check_under(&self, at: usize, low: Option<usize>, high: Option<usize>) -> usize {
            if at == NIL {
                return 0;
            }
            if let Some(low) = low {
                assert_eq!(self.order(low, at), Ordering::Less, "order");
            }
            if let Some(high) = high {
                assert_eq!(self.order(at, high), Ordering::Less, "order");
            }
            let node = &self.nodes[at];
            assert!(self.values[at].is_some(), "a node holds a value");
            let (left, right) = (node.left, node.right);
            let count =
                1 + self.check_under(left, low, Some(at)) + self.check_under(right, Some(at), high);
            let (lh, rh) = (self.height(left), self.height(right));
            assert!(lh.abs_diff(rh) <= 1, "balance");
            assert_eq!(node.height, 1 + lh.max(rh), "height");
            let mut max_end = node.span.end;
            for child in [left, right] {
                if child != NIL {
                    max_end = max_end.max(self.nodes[child].max_end);
                }
            }
            assert_eq!(node.max_end, max_end, "largest end");
            count
        }
    }

    fn values<'a, V: Copy + 'a, C: 'a>(entries: impl Iterator<Item = Entry<'a, C, V>>) -> Vec<V> {
        entries.map(|entry| *entry.value).collect()
    }

    #[test]
    fn empty_ranges_are_refused() {
        assert_eq!(Span::new(5, 5), Err(EmptyRange));
        assert_eq!(Span::new(6, 5), Err(EmptyRange));
    }

    #[test]
    fn ranges_are_half_open() {
        let mut tree = IntervalTree::new();
        tree.insert(span(540, 630), "planning");
        assert!(!tree.overlaps(span(630, 700)));
        assert!(!tree.overlaps(span(480, 540)));
        assert!(tree.overlaps(span(629, 630)));
        assert_eq!(values(tree.at(540)), ["planning"]);
        assert!(tree.at(630).next().is_none());
    }

    #[test]
    fn results_are_ordered_by_start_end_and_insertion() {
        let mut notes = IntervalTree::new();
        notes.insert(span(5, 9), "misspelling");
        notes.insert(span(0, 14), "heading");
        notes.insert(span(5, 7), "short");
        notes.insert(span(5, 9), "link");
        notes.check();
        assert_eq!(
            values(notes.at(6)),
            ["heading", "short", "misspelling", "link"]
        );
        assert_eq!(
            values(notes.iter()),
            ["heading", "short", "misspelling", "link"]
        );
        assert_eq!(values(notes.exactly(span(5, 9))), ["misspelling", "link"]);
        assert!(notes.exactly(span(5, 8)).next().is_none());
    }

    #[test]
    fn removing_keeps_the_others_and_their_ids() {
        let mut tree = IntervalTree::new();
        let ids: Vec<_> = (0..50)
            .map(|i| tree.insert(span(i % 7, i % 7 + 3), i))
            .collect();
        for &id in ids.iter().step_by(3) {
            let value = *tree.get(id).unwrap().value;
            assert_eq!(tree.remove(id), value);
            tree.check();
        }
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(tree.get(id).is_some(), i % 3 != 0);
            if let Some(entry) = tree.get(id) {
                assert_eq!(*entry.value, i64::try_from(i).unwrap());
            }
        }
        let again = tree.insert(span(0, 1), 99);
        assert!(
            ids.iter().step_by(3).any(|&id| id == again),
            "a free slot is reused"
        );
        tree.check();
    }

    #[test]
    #[should_panic(expected = "the id names an entry in this tree")]
    fn removing_twice_panics() {
        let mut tree = IntervalTree::new();
        let id = tree.insert(span(0, 1), ());
        tree.remove(id);
        tree.remove(id);
    }

    #[test]
    fn gaps_fill_the_window_around_entries() {
        let mut tree = IntervalTree::new();
        assert_eq!(tree.gaps(span(0, 10)), [span(0, 10)]);
        tree.insert(span(2, 4), ());
        tree.insert(span(3, 5), ()); // overlaps the first: no gap between
        tree.insert(span(5, 6), ()); // touches the second: no gap between
        tree.insert(span(8, 12), ()); // runs past the window
        tree.insert(span(-3, 1), ()); // starts before it
        assert_eq!(tree.gaps(span(0, 10)), [span(1, 2), span(6, 8)]);
        assert_eq!(tree.gaps(span(2, 6)), []);
        assert_eq!(tree.gaps(span(6, 8)), [span(6, 8)]);
        assert_eq!(tree.gaps(span(-5, 0)), [span(-5, -3)]);
        tree.insert(span(-10, 20), ());
        assert_eq!(tree.gaps(span(0, 10)), []);
    }

    #[test]
    fn ints_and_floats_mix_exactly() {
        let int = Number::from;
        let float = |value: f64| Number::try_from(value).unwrap();
        let two_53 = 1_i64 << 53;
        let mut tree = IntervalTree::new();
        tree.insert(Span::new(int(two_53), int(two_53 + 2)).unwrap(), "ints");
        tree.insert(Span::new(float(0.5), float(f64::INFINITY)).unwrap(), "open");
        // 2^53 + 1 is not a float, and a float tree would have lost it.
        assert_eq!(values(tree.at(int(two_53 + 1))), ["open", "ints"]);
        assert_eq!(values(tree.at(float(two_53 as f64))), ["open", "ints"]);
        assert!(tree.at(int(two_53 + 2)).nth(1).is_none());
        // An int finds an entry on the equal float range, and the reverse.
        let on = Span::new(int(two_53), float((two_53 + 2) as f64)).unwrap();
        assert_eq!(values(tree.exactly(on)), ["ints"]);
        assert_eq!(
            tree.gaps(Span::new(int(0), int(1)).unwrap()),
            [Span::new(int(0), float(0.5)).unwrap()]
        );
    }

    #[test]
    fn clearing_hands_back_every_value() {
        let mut tree = IntervalTree::new();
        for i in 0..10 {
            tree.insert(span(i, i + 1), i);
        }
        let mut cleared = tree.clear();
        cleared.sort_unstable();
        assert_eq!(cleared, (0..10).collect::<Vec<_>>());
        assert!(tree.is_empty());
        assert!(tree.iter().next().is_none());
        tree.insert(span(0, 1), 0);
        tree.check();
    }

    #[test]
    fn stays_balanced_through_sorted_inserts_and_removals() {
        // Sorted input is the classic way to unbalance a plain search tree.
        let mut tree = IntervalTree::new();
        let ids: Vec<_> = (0..1_000)
            .map(|i| tree.insert(span(i, i + 10), i))
            .collect();
        tree.check();
        assert!(
            tree.nodes[tree.root].height <= 15,
            "1,000 entries fit in 15 levels"
        );
        for &id in &ids[..900] {
            tree.remove(id);
        }
        tree.check();
        let found = values(tree.overlapping(span(995, 1_000)));
        assert_eq!(found, (986..1_000).collect::<Vec<_>>());
    }

    proptest::proptest! {
        #![proptest_config(proptest::test_runner::Config {
            cases: 200,
            rng_seed: proptest::test_runner::RngSeed::Fixed(0xA71_7EE5),
            failure_persistence: None,
            ..proptest::test_runner::Config::default()
        })]

        #[test]
        fn stays_valid_through_any_inserts_and_removals(
            ops in proptest::collection::vec(
                (0_i64..20, 1_i64..5, proptest::bool::weighted(0.6), 0_usize..64),
                0..200,
            )
        ) {
            let mut tree = IntervalTree::new();
            let mut ids = Vec::new();
            for (start, width, insert, pick) in ops {
                if insert || ids.is_empty() {
                    ids.push(tree.insert(span(start, start + width), start));
                } else {
                    tree.remove(ids.swap_remove(pick % ids.len()));
                }
                tree.check();
            }
        }
    }
}
