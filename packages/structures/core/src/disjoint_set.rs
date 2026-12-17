//! Groups that merge, with a fast answer to whether two items share one.
//!
//! Items are dense ids, `0` to `len() - 1`, given out in the order items
//! are added. The Python binding interns objects to ids in that order, so
//! an id is also the item's place in the order of adding.
//!
//! Merging is by size with path halving, which makes every call amortised
//! inverse-Ackermann time: below 5 for any input that fits in memory. Each
//! group also keeps its members in a ring, so listing a group costs its
//! size rather than a scan of every item.

/// Groups of ids that only ever merge.
///
/// Every id names an item in the set; a method given an id at or beyond
/// [`len`](Self::len) panics. Reads take `&mut self` because finding a
/// group shortens the paths it walks, which changes no answer.
#[derive(Clone, Debug, Default)]
pub struct DisjointSet {
    /// Each id's parent. A root is its own parent and represents its group.
    parent: Vec<usize>,
    /// The size of each root's group. Left stale once an id stops being a root.
    size: Vec<usize>,
    /// The next member of each id's group, as a ring.
    next: Vec<usize>,
    groups: usize,
}

impl DisjointSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of items.
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    /// Whether there are no items.
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// The number of groups.
    pub fn group_count(&self) -> usize {
        self.groups
    }

    /// Adds an item as a group of one and returns its id, which is the
    /// previous [`len`](Self::len).
    pub fn add(&mut self) -> usize {
        let id = self.parent.len();
        self.parent.push(id);
        self.size.push(1);
        self.next.push(id);
        self.groups += 1;
        id
    }

    /// Adds `count` items, each a group of one, with the next ids in order.
    pub fn extend(&mut self, count: usize) {
        let start = self.parent.len();
        let end = start + count;
        self.parent.extend(start..end);
        self.size.resize(end, 1);
        self.next.extend(start..end);
        self.groups += count;
    }

    /// The root of an id's group, halving the path to it on the way.
    pub fn find(&mut self, mut id: usize) -> usize {
        while self.parent[id] != id {
            let grandparent = self.parent[self.parent[id]];
            self.parent[id] = grandparent;
            id = grandparent;
        }
        id
    }

    /// Joins the groups of `a` and `b`, and returns whether two groups became
    /// one. The larger group's root represents the result; between groups of
    /// equal size, `a`'s does.
    pub fn merge(&mut self, a: usize, b: usize) -> bool {
        let (mut keep, mut join) = (self.find(a), self.find(b));
        if keep == join {
            return false;
        }
        if self.size[keep] < self.size[join] {
            std::mem::swap(&mut keep, &mut join);
        }
        self.parent[join] = keep;
        self.size[keep] += self.size[join];
        // Swapping the successors of one member of each ring splices the
        // two rings into one.
        self.next.swap(keep, join);
        self.groups -= 1;
        true
    }

    /// Merges each pair in order, as repeated [`merge`](Self::merge) calls
    /// would, and returns how many joined two groups.
    pub fn merge_many(&mut self, pairs: impl IntoIterator<Item = (usize, usize)>) -> usize {
        pairs.into_iter().filter(|&(a, b)| self.merge(a, b)).count()
    }

    /// Whether `a` and `b` share a group.
    pub fn connected(&mut self, a: usize, b: usize) -> bool {
        self.find(a) == self.find(b)
    }

    /// The number of items in an id's group.
    pub fn size(&mut self, id: usize) -> usize {
        let root = self.find(id);
        self.size[root]
    }

    /// The members of an id's group, starting with the id, in no other
    /// particular order. Costs the size of the group.
    pub fn group(&self, id: usize) -> Vec<usize> {
        let mut members = vec![id];
        let mut member = self.next[id];
        while member != id {
            members.push(member);
            member = self.next[member];
        }
        members
    }

    /// The root of every id, in id order.
    pub fn roots(&mut self) -> Vec<usize> {
        (0..self.len()).map(|id| self.find(id)).collect()
    }

    /// Whether this set holds the groups that another set's [`roots`]
    /// describe, given the id here of each of its items.
    ///
    /// `roots[i]` is the representative of the other set's item `i`, and
    /// `ids[i]` is the id of that same item in this set. The sets are equal
    /// when each of the other's representatives stands for exactly one of
    /// ours, and each of ours for one of theirs. Costs O(n).
    ///
    /// [`roots`]: Self::roots
    pub fn same_groups(&mut self, roots: &[usize], ids: &[usize]) -> bool {
        const UNSET: usize = usize::MAX;
        let count = self.len();
        if roots.len() != count || ids.len() != count {
            return false;
        }
        let mut seen = vec![false; count];
        let mut ours_for_theirs = vec![UNSET; count];
        let mut theirs_for_ours = vec![UNSET; count];
        for (&their_root, &id) in roots.iter().zip(ids) {
            // An id named twice leaves another item of ours unnamed.
            if their_root >= count || std::mem::replace(&mut seen[id], true) {
                return false;
            }
            let our_root = self.find(id);
            match (ours_for_theirs[their_root], theirs_for_ours[our_root]) {
                (UNSET, UNSET) => {
                    ours_for_theirs[their_root] = our_root;
                    theirs_for_ours[our_root] = their_root;
                }
                (ours, theirs) if ours == our_root && theirs == their_root => {}
                _ => return false,
            }
        }
        true
    }

    /// Every group, ordered by its smallest id, with each group's ids in
    /// ascending order. Costs O(n).
    pub fn groups(&mut self) -> Vec<Vec<usize>> {
        const UNSEEN: usize = usize::MAX;
        let mut index_of_root = vec![UNSEEN; self.len()];
        let mut groups: Vec<Vec<usize>> = Vec::with_capacity(self.groups);
        for id in 0..self.len() {
            let root = self.find(id);
            if index_of_root[root] == UNSEEN {
                index_of_root[root] = groups.len();
                groups.push(Vec::with_capacity(self.size[root]));
            }
            groups[index_of_root[root]].push(id);
        }
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted(mut ids: Vec<usize>) -> Vec<usize> {
        ids.sort_unstable();
        ids
    }

    #[test]
    fn starts_empty() {
        let mut set = DisjointSet::new();
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert_eq!(set.group_count(), 0);
        assert!(set.groups().is_empty());
    }

    #[test]
    fn adds_ids_in_order_as_groups_of_one() {
        let mut set = DisjointSet::new();
        assert_eq!(set.add(), 0);
        assert_eq!(set.add(), 1);
        set.extend(2);
        assert_eq!(set.add(), 4);
        assert_eq!(set.len(), 5);
        assert_eq!(set.group_count(), 5);
        assert_eq!(
            set.groups(),
            vec![vec![0], vec![1], vec![2], vec![3], vec![4]]
        );
        assert_eq!(set.group(3), vec![3]);
        assert_eq!(set.size(3), 1);
    }

    #[test]
    fn merge_says_whether_two_groups_became_one() {
        let mut set = DisjointSet::new();
        set.extend(3);
        assert!(set.merge(0, 1));
        assert!(!set.merge(1, 0));
        assert!(!set.merge(2, 2));
        assert!(set.connected(0, 1));
        assert!(!set.connected(0, 2));
        assert_eq!(set.group_count(), 2);
        assert_eq!(set.size(1), 2);
    }

    #[test]
    fn the_first_root_represents_groups_of_equal_size() {
        let mut set = DisjointSet::new();
        set.extend(4);
        set.merge(1, 0);
        assert_eq!(set.find(0), 1);
        set.merge(3, 2);
        set.merge(2, 0);
        assert_eq!(set.find(1), 3);
    }

    #[test]
    fn the_larger_group_represents_the_result() {
        let mut set = DisjointSet::new();
        set.extend(4);
        set.merge(0, 1);
        set.merge(0, 2);
        set.merge(3, 0);
        assert_eq!(set.find(3), 0);
    }

    #[test]
    fn groups_come_in_order_of_their_smallest_id() {
        let mut set = DisjointSet::new();
        set.extend(6);
        set.merge(4, 1);
        set.merge(5, 0);
        set.merge(3, 4);
        assert_eq!(set.groups(), vec![vec![0, 5], vec![1, 3, 4], vec![2]]);
        assert_eq!(set.roots(), vec![5, 4, 2, 4, 4, 5]);
    }

    #[test]
    fn a_group_lists_every_member_once() {
        let mut set = DisjointSet::new();
        set.extend(8);
        for (a, b) in [(0, 1), (2, 3), (1, 3), (4, 5), (6, 7), (5, 7), (0, 7)] {
            set.merge(a, b);
        }
        for id in 0..8 {
            let group = set.group(id);
            assert_eq!(group[0], id);
            assert_eq!(sorted(group), (0..8).collect::<Vec<_>>());
        }
    }

    #[test]
    fn same_groups_ignores_order_and_representatives() {
        let mut ours = DisjointSet::new();
        ours.extend(5);
        ours.merge_many([(0, 1), (2, 3), (3, 4)]);
        let mut theirs = DisjointSet::new();
        theirs.extend(5);
        // Their item i is our item 4 - i, and their representatives differ.
        theirs.merge_many([(3, 4), (1, 0), (2, 1)]);
        let ids: Vec<usize> = (0..5).map(|i| 4 - i).collect();
        assert!(ours.same_groups(&theirs.roots(), &ids));
        theirs.merge(0, 4);
        assert!(!ours.same_groups(&theirs.roots(), &ids));
    }

    #[test]
    fn same_groups_needs_the_same_partition_of_every_item() {
        let mut ours = DisjointSet::new();
        ours.extend(4);
        ours.merge_many([(0, 1), (2, 3)]);
        let identity = [0, 1, 2, 3];
        // One group split differently, with the same group sizes.
        assert!(!ours.same_groups(&[0, 2, 2, 0], &identity));
        // A group of theirs spanning two of ours.
        assert!(!ours.same_groups(&[0, 0, 0, 0], &identity));
        // Two groups of theirs within one of ours.
        assert!(!ours.same_groups(&[0, 1, 2, 2], &identity));
        // An id named twice, or a length that differs.
        assert!(!ours.same_groups(&[0, 0, 2, 2], &[0, 0, 2, 3]));
        assert!(!ours.same_groups(&[0, 0, 2], &[0, 1, 2]));
        assert!(ours.same_groups(&[1, 1, 3, 3], &identity));
    }

    #[test]
    fn merge_many_counts_the_joins() {
        let mut set = DisjointSet::new();
        set.extend(5);
        assert_eq!(set.merge_many([(0, 1), (1, 0), (2, 3), (3, 1), (4, 4)]), 3);
        assert_eq!(set.group_count(), 2);
        assert_eq!(set.merge_many([]), 0);
    }

    #[test]
    fn ten_thousand_merges_make_one_group() {
        let mut set = DisjointSet::new();
        set.extend(10_000);
        for id in 1..10_000 {
            assert!(set.merge(id, id - 1));
        }
        assert_eq!(set.group_count(), 1);
        let root = set.find(0);
        assert!((0..10_000).all(|id| set.find(id) == root));
        assert_eq!(set.size(9_999), 10_000);
        assert_eq!(set.group(0).len(), 10_000);
    }
}
