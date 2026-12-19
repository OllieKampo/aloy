//! A priority queue whose items can change priority or leave while queued.
//!
//! Items are small integer ids. The Python binding gives each distinct
//! Python object an id as it enters and reuses ids that leave, so the ids
//! stay dense and the position table stays small.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

use crate::priority::{Kind, Priority};

/// Children per node. A wider heap is shallower, so a priority change
/// moves through fewer levels, which suits a queue that is re-prioritised
/// often.
const ARITY: usize = 4;

/// Marks an id that is not queued in the position table.
const ABSENT: usize = usize::MAX;

/// Which of two items with equal priorities comes out first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ties {
    /// The one pushed first, so a search gives the same result on every run.
    #[default]
    Fifo,
    /// The one pushed last, for a search that prefers what it found last.
    Lifo,
}

/// The error for a priority of the wrong kind: a number pushed into a
/// queue of tuples, or a tuple into a queue of numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KindError {
    /// The kind of priority the queue holds.
    pub queued: Kind,
    /// The kind of priority that was offered.
    pub offered: Kind,
}

impl fmt::Display for KindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the queue holds {} priorities and cannot compare them with {}",
            match self.queued {
                Kind::Number => "number",
                Kind::Tuple => "tuple",
            },
            self.offered
        )
    }
}

impl Error for KindError {}

#[derive(Clone, Debug)]
struct Entry {
    id: usize,
    /// When the entry took its current priority. Breaks ties.
    seq: u64,
    priority: Priority,
}

/// A queue that pops the smallest priority first, and lets the priority of
/// any queued item change.
///
/// Each item is queued at most once. Pushing a queued item with a new
/// priority moves it, as though it had just been pushed; pushing it with
/// the priority it already has changes nothing.
///
/// ```
/// use aloy_structures_core::number::Number;
/// use aloy_structures_core::priority::Priority;
/// use aloy_structures_core::priority_queue::PriorityQueue;
///
/// let p = |value: i64| Priority::from(Number::from(value));
/// let mut jobs = PriorityQueue::default();
/// jobs.push(0, p(5)).unwrap();
/// jobs.push(1, p(9)).unwrap();
/// jobs.push(1, p(1)).unwrap(); // re-prioritise
/// assert_eq!(jobs.pop(), Some((1, p(1))));
/// assert_eq!(jobs.remove(0), Some(p(5)));
/// assert!(jobs.is_empty());
/// ```
///
/// | Operation | Cost |
/// | --- | --- |
/// | `push`, `pop`, `remove` | O(log n) |
/// | `peek`, `get`, `contains`, `len` | O(1) |
/// | `sorted`, `in_push_order` | O(n log n) |
#[derive(Clone, Debug, Default)]
pub struct PriorityQueue {
    heap: Vec<Entry>,
    /// The heap position of each id, or `ABSENT`.
    positions: Vec<usize>,
    next_seq: u64,
    reverse: bool,
    ties: Ties,
}

impl PriorityQueue {
    /// Makes an empty queue. With `reverse`, the largest priority pops first.
    pub fn new(reverse: bool, ties: Ties) -> Self {
        Self {
            reverse,
            ties,
            ..Self::default()
        }
    }

    /// Whether the largest priority pops first.
    pub const fn reverse(&self) -> bool {
        self.reverse
    }

    /// Which of two equal priorities pops first.
    pub const fn ties(&self) -> Ties {
        self.ties
    }

    /// The number of queued items.
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// Whether no item is queued.
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// The kind of priority queued, or `None` when the queue is empty and
    /// will take either.
    pub fn kind(&self) -> Option<Kind> {
        self.heap.first().map(|entry| entry.priority.kind())
    }

    /// Whether an id is queued.
    pub fn contains(&self, id: usize) -> bool {
        self.position(id).is_some()
    }

    /// The priority of a queued id.
    pub fn get(&self, id: usize) -> Option<&Priority> {
        self.position(id).map(|pos| &self.heap[pos].priority)
    }

    /// The id that pops next, with its priority, leaving it queued.
    pub fn peek(&self) -> Option<(usize, &Priority)> {
        self.heap.first().map(|entry| (entry.id, &entry.priority))
    }

    /// Fails if a priority of this kind cannot join the queue as it is.
    pub fn check(&self, kind: Kind) -> Result<(), KindError> {
        match self.kind() {
            Some(queued) if queued != kind => Err(KindError {
                queued,
                offered: kind,
            }),
            _ => Ok(()),
        }
    }

    /// Queues an id, or changes its priority if it is already queued.
    ///
    /// The position table grows to the largest id pushed, so ids should be
    /// small and reused.
    pub fn push(&mut self, id: usize, priority: Priority) -> Result<(), KindError> {
        self.check(priority.kind())?;
        self.push_checked(id, priority);
        Ok(())
    }

    /// Pushes every pair in order, or none of them if any priority is of
    /// the wrong kind.
    pub fn push_many(&mut self, pairs: Vec<(usize, Priority)>) -> Result<(), KindError> {
        if let Some((_, first)) = pairs.first() {
            let kind = self.kind().unwrap_or(first.kind());
            for (_, priority) in &pairs {
                if priority.kind() != kind {
                    return Err(KindError {
                        queued: kind,
                        offered: priority.kind(),
                    });
                }
            }
        }
        for (id, priority) in pairs {
            self.push_checked(id, priority);
        }
        Ok(())
    }

    /// Removes and returns the id that pops next, with its priority.
    pub fn pop(&mut self) -> Option<(usize, Priority)> {
        if self.heap.is_empty() {
            return None;
        }
        let entry = self.take(0);
        Some((entry.id, entry.priority))
    }

    /// Pops up to `count` ids, fewer if the queue runs out.
    pub fn pop_many(&mut self, count: usize) -> Vec<(usize, Priority)> {
        let mut popped = Vec::with_capacity(count.min(self.len()));
        while popped.len() < count {
            match self.pop() {
                Some(pair) => popped.push(pair),
                None => break,
            }
        }
        popped
    }

    /// Pops every id whose priority is due by `limit`: at or below it, or
    /// at or above it in a reversed queue.
    pub fn pop_through(&mut self, limit: &Priority) -> Result<Vec<(usize, Priority)>, KindError> {
        self.check(limit.kind())?;
        let mut popped = Vec::new();
        while let Some(entry) = self.heap.first() {
            if self.directed(entry.priority.cmp(limit)) == Ordering::Greater {
                break;
            }
            let entry = self.take(0);
            popped.push((entry.id, entry.priority));
        }
        Ok(popped)
    }

    /// Removes a queued id and returns its priority.
    pub fn remove(&mut self, id: usize) -> Option<Priority> {
        let pos = self.position(id)?;
        Some(self.take(pos).priority)
    }

    /// Removes every id.
    pub fn clear(&mut self) {
        self.heap.clear();
        self.positions.clear();
        self.next_seq = 0;
    }

    /// Every queued id with its priority, in the order they would pop.
    pub fn sorted(&self) -> Vec<(usize, &Priority)> {
        let mut entries: Vec<&Entry> = self.heap.iter().collect();
        entries.sort_unstable_by(|a, b| self.order(a, b));
        entries.into_iter().map(|e| (e.id, &e.priority)).collect()
    }

    /// Every queued id with its priority, in the order they took their
    /// priorities. Pushing them in this order into an empty queue with the
    /// same settings rebuilds this queue, whichever rule breaks ties.
    pub fn in_push_order(&self) -> Vec<(usize, &Priority)> {
        let mut entries: Vec<&Entry> = self.heap.iter().collect();
        entries.sort_unstable_by_key(|entry| entry.seq);
        entries.into_iter().map(|e| (e.id, &e.priority)).collect()
    }

    fn position(&self, id: usize) -> Option<usize> {
        self.positions.get(id).copied().filter(|&pos| pos != ABSENT)
    }

    fn take_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        seq
    }

    fn push_checked(&mut self, id: usize, priority: Priority) {
        if let Some(pos) = self.position(id) {
            if self.heap[pos].priority == priority {
                return;
            }
            let seq = self.take_seq();
            let entry = &mut self.heap[pos];
            entry.priority = priority;
            entry.seq = seq;
            let pos = self.sift_up(pos);
            self.sift_down(pos);
        } else {
            if id >= self.positions.len() {
                self.positions.resize(id + 1, ABSENT);
            }
            let seq = self.take_seq();
            let pos = self.heap.len();
            self.heap.push(Entry { id, seq, priority });
            self.positions[id] = pos;
            self.sift_up(pos);
        }
    }

    /// Removes the entry at a heap position and restores the heap.
    fn take(&mut self, pos: usize) -> Entry {
        let last = self.heap.len() - 1;
        self.swap(pos, last);
        let entry = self.heap.pop().expect("the heap is not empty");
        self.positions[entry.id] = ABSENT;
        if pos < self.heap.len() {
            let pos = self.sift_up(pos);
            self.sift_down(pos);
        }
        entry
    }

    /// Turns a priority comparison into pop order: reversed when the
    /// largest pops first.
    fn directed(&self, ordering: Ordering) -> Ordering {
        if self.reverse {
            ordering.reverse()
        } else {
            ordering
        }
    }

    /// The pop order of two entries. Never `Equal`, because no two entries
    /// share a sequence number.
    fn order(&self, a: &Entry, b: &Entry) -> Ordering {
        self.directed(a.priority.cmp(&b.priority))
            .then_with(|| match self.ties {
                Ties::Fifo => a.seq.cmp(&b.seq),
                Ties::Lifo => b.seq.cmp(&a.seq),
            })
    }

    fn before(&self, a: usize, b: usize) -> bool {
        self.order(&self.heap[a], &self.heap[b]) == Ordering::Less
    }

    fn swap(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        self.positions[self.heap[a].id] = a;
        self.positions[self.heap[b].id] = b;
    }

    fn sift_up(&mut self, mut pos: usize) -> usize {
        while pos > 0 {
            let parent = (pos - 1) / ARITY;
            if !self.before(pos, parent) {
                break;
            }
            self.swap(pos, parent);
            pos = parent;
        }
        pos
    }

    fn sift_down(&mut self, mut pos: usize) {
        loop {
            let first = pos * ARITY + 1;
            if first >= self.heap.len() {
                return;
            }
            let end = (first + ARITY).min(self.heap.len());
            let mut best = first;
            for child in first + 1..end {
                if self.before(child, best) {
                    best = child;
                }
            }
            if !self.before(best, pos) {
                return;
            }
            self.swap(pos, best);
            pos = best;
        }
    }
}

/// Two queues are equal when their settings match and they would pop the
/// same ids, with equal priorities, in the same order.
impl PartialEq for PriorityQueue {
    fn eq(&self, other: &Self) -> bool {
        self.reverse == other.reverse
            && self.ties == other.ties
            && self.len() == other.len()
            && self.sorted() == other.sorted()
    }
}

impl Eq for PriorityQueue {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::Number;

    fn p(value: i64) -> Priority {
        Priority::from(Number::from(value))
    }

    fn pf(value: f64) -> Priority {
        Priority::from(Number::try_from(value).unwrap())
    }

    fn tuple(values: &[i64]) -> Priority {
        Priority::Tuple(values.iter().map(|&v| Number::from(v)).collect())
    }

    fn drain(queue: &mut PriorityQueue) -> Vec<usize> {
        std::iter::from_fn(|| queue.pop().map(|(id, _)| id)).collect()
    }

    #[test]
    fn pops_smallest_first_and_largest_when_reversed() {
        for (reverse, expected) in [(false, vec![1, 2, 0]), (true, vec![0, 2, 1])] {
            let mut queue = PriorityQueue::new(reverse, Ties::Fifo);
            queue
                .push_many(vec![(0, p(9)), (1, p(1)), (2, p(5))])
                .unwrap();
            assert_eq!(drain(&mut queue), expected);
        }
    }

    #[test]
    fn ties_pop_first_in_first_out_or_last_in_first_out() {
        for (ties, expected) in [(Ties::Fifo, vec![0, 1, 2]), (Ties::Lifo, vec![2, 1, 0])] {
            let mut queue = PriorityQueue::new(false, ties);
            for id in 0..3 {
                queue.push(id, p(1)).unwrap();
            }
            assert_eq!(drain(&mut queue), expected);
        }
    }

    #[test]
    fn repushing_the_same_priority_keeps_the_place_among_ties() {
        let mut queue = PriorityQueue::default();
        queue.push_many(vec![(0, p(1)), (1, p(1))]).unwrap();
        queue.push(0, pf(1.0)).unwrap();
        assert_eq!(queue.get(0), Some(&p(1)));
        assert!(matches!(
            queue.get(0),
            Some(Priority::Number(Number::Int(1)))
        ));
        assert_eq!(drain(&mut queue), vec![0, 1]);
    }

    #[test]
    fn a_changed_priority_counts_as_newly_pushed() {
        let mut queue = PriorityQueue::default();
        queue.push_many(vec![(0, p(2)), (1, p(1))]).unwrap();
        queue.push(0, p(1)).unwrap();
        assert_eq!(drain(&mut queue), vec![1, 0]);
    }

    #[test]
    fn the_design_job_queue_example_holds() {
        let (report, backup, email) = (0, 1, 2);
        let mut jobs = PriorityQueue::default();
        jobs.push_many(vec![(report, p(5)), (backup, p(9)), (email, p(2))])
            .unwrap();
        jobs.push(backup, p(1)).unwrap();
        assert_eq!(jobs.remove(report), Some(p(5)));
        assert_eq!(jobs.get(email), Some(&p(2)));
        assert!(!jobs.contains(report));
        let due = jobs.pop_through(&p(2)).unwrap();
        assert_eq!(due, vec![(backup, p(1)), (email, p(2))]);
    }

    #[test]
    fn pop_through_includes_the_limit_and_follows_the_direction() {
        let mut queue = PriorityQueue::new(true, Ties::Fifo);
        queue
            .push_many(vec![(0, p(1)), (1, p(5)), (2, p(3))])
            .unwrap();
        let due = queue.pop_through(&p(3)).unwrap();
        assert_eq!(due, vec![(1, p(5)), (2, p(3))]);
        assert_eq!(queue.pop_through(&p(3)).unwrap(), vec![]);
    }

    #[test]
    fn a_queue_holds_one_kind_of_priority_at_a_time() {
        let mut queue = PriorityQueue::default();
        queue.push(0, p(1)).unwrap();
        let wrong = KindError {
            queued: Kind::Number,
            offered: Kind::Tuple,
        };
        assert_eq!(queue.push(1, tuple(&[1])), Err(wrong));
        assert_eq!(queue.push(0, tuple(&[1])), Err(wrong));
        assert_eq!(queue.pop_through(&tuple(&[1])), Err(wrong));
        queue.clear();
        queue.push(1, tuple(&[1, 2])).unwrap();
        assert_eq!(queue.kind(), Some(Kind::Tuple));
    }

    #[test]
    fn push_many_is_all_or_nothing() {
        let mut queue = PriorityQueue::default();
        queue.push(0, p(3)).unwrap();
        let mixed = vec![(1, p(1)), (2, tuple(&[1]))];
        assert!(queue.push_many(mixed).is_err());
        assert_eq!(queue.len(), 1);
        let mixed_in_empty = vec![(1, tuple(&[1])), (2, p(1))];
        assert!(PriorityQueue::default().push_many(mixed_in_empty).is_err());
    }

    #[test]
    fn push_many_applies_pairs_in_order() {
        let mut queue = PriorityQueue::default();
        queue.push_many(vec![(0, p(5)), (0, p(1))]).unwrap();
        assert_eq!(queue.len(), 1);
        assert_eq!(queue.get(0), Some(&p(1)));
    }

    #[test]
    fn pop_many_stops_when_the_queue_runs_out() {
        let mut queue = PriorityQueue::default();
        queue.push_many(vec![(0, p(2)), (1, p(1))]).unwrap();
        assert_eq!(queue.pop_many(5), vec![(1, p(1)), (0, p(2))]);
        assert_eq!(queue.pop_many(5), vec![]);
        assert_eq!(queue.pop(), None);
    }

    #[test]
    fn push_order_rebuilds_the_queue_under_either_tie_rule() {
        for ties in [Ties::Fifo, Ties::Lifo] {
            let mut queue = PriorityQueue::new(false, ties);
            queue
                .push_many(vec![(0, p(1)), (1, p(1)), (2, p(0)), (3, p(1))])
                .unwrap();
            queue.push(2, p(1)).unwrap();
            queue.push(0, p(1)).unwrap();
            let mut rebuilt = PriorityQueue::new(false, ties);
            let pairs = queue
                .in_push_order()
                .into_iter()
                .map(|(id, p)| (id, p.clone()));
            rebuilt.push_many(pairs.collect()).unwrap();
            assert_eq!(rebuilt, queue);
            assert_eq!(rebuilt.sorted(), queue.sorted());
        }
    }

    #[test]
    fn equality_needs_the_same_settings_and_the_same_pops() {
        let build = |ties, ids: &[usize]| {
            let mut queue = PriorityQueue::new(false, ties);
            for &id in ids {
                queue.push(id, p(1)).unwrap();
            }
            queue
        };
        assert_eq!(build(Ties::Fifo, &[0, 1]), build(Ties::Fifo, &[0, 1]));
        assert_ne!(build(Ties::Fifo, &[0, 1]), build(Ties::Fifo, &[1, 0]));
        assert_ne!(build(Ties::Fifo, &[0]), build(Ties::Lifo, &[0]));
        let mut float = PriorityQueue::default();
        float.push(0, pf(1.0)).unwrap();
        assert_eq!(build(Ties::Fifo, &[0]), float);
    }

    #[test]
    fn errors_describe_the_kinds() {
        let error = KindError {
            queued: Kind::Tuple,
            offered: Kind::Number,
        };
        assert_eq!(
            error.to_string(),
            "the queue holds tuple priorities and cannot compare them with a number"
        );
    }
}
