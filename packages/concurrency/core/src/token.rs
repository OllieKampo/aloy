//! A flag that is set once, by a call or at a deadline, and stays set.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::wait::{self, Attempt, Line, Place, Rest, Sleeper, WaitError};

/// A flag that wakes every waiter once it is set.
///
/// Nothing runs behind a deadline. Whoever looks at the token compares it
/// with the clock, and whoever waits on it sleeps no longer than that.
#[derive(Default)]
pub struct Token {
    /// Written under the lock of `waiters`, and read without it.
    set: AtomicBool,
    deadline: Option<Instant>,
    waiters: Mutex<Line>,
}

impl Token {
    /// Makes a token that is not set. It sets itself at the deadline, if it
    /// has one.
    #[must_use]
    pub fn new(deadline: Option<Instant>) -> Self {
        Self {
            deadline,
            ..Self::default()
        }
    }

    fn waiters(&self) -> MutexGuard<'_, Line> {
        self.waiters.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sets the token and wakes every waiter. Setting it again does nothing.
    pub fn set(&self) {
        let waiters = {
            let mut waiters = self.waiters();
            self.set.store(true, Ordering::Release);
            waiters.all()
        };
        for waiter in waiters {
            waiter.wake();
        }
    }

    /// Whether it is set.
    pub fn is_set(&self) -> bool {
        self.set.load(Ordering::Acquire)
            || self
                .deadline
                .is_some_and(|deadline| deadline <= Instant::now())
    }

    /// When it sets itself, if it does.
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    /// The time left until it is set, or `None` if it has no deadline and
    /// is not set.
    pub fn remaining(&self) -> Option<Duration> {
        if self.set.load(Ordering::Acquire) {
            return Some(Duration::ZERO);
        }
        let deadline = self.deadline?;
        Some(deadline.saturating_duration_since(Instant::now()))
    }

    /// Whether it is set. If not, the waiter joins the line of those that are
    /// woken when it is, in the same step. Nobody wakes them at the deadline.
    pub fn is_set_or_wait(&self, place: &mut Place) -> bool {
        let mut waiters = self.waiters();
        if self.is_set() {
            return true;
        }
        waiters.join(place);
        false
    }

    /// Takes a waiter out of the line.
    pub fn leave(&self, place: &mut Place) {
        self.waiters().leave(place);
    }

    /// Waits until it is set. `sleep` is called whenever the thread has to
    /// wait. It must call [`Rest::rest`], and returns an error to end the
    /// wait.
    ///
    /// # Errors
    ///
    /// The error that `sleep` returned.
    pub fn wait_with<E>(&self, sleep: impl FnMut(Rest<'_>) -> Result<(), E>) -> Result<(), E> {
        let attempt = |place: Option<&mut Place>| {
            let set = match place {
                None => self.is_set(),
                Some(place) => {
                    let set = self.is_set_or_wait(place);
                    if set {
                        self.leave(place);
                    }
                    set
                }
            };
            if set {
                Attempt::Done(())
            } else {
                Attempt::Wait(self.deadline)
            }
        };
        let ready = || self.is_set();
        match wait::wait(
            attempt,
            &ready,
            || wait::alone(Sleeper::new()),
            sleep,
            |place| self.leave(place),
        ) {
            Err(WaitError::GaveUp(reason)) => Err(reason),
            Ok(()) | Err(WaitError::Closed) => Ok(()),
        }
    }
}

impl fmt::Debug for Token {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Token")
            .field("set", &self.is_set())
            .field("remaining", &self.remaining())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    const LONG: Duration = Duration::from_secs(20);

    fn within(limit: Duration) -> impl FnMut(Rest<'_>) -> Result<(), &'static str> {
        let until = Some(Instant::now() + limit);
        move |rest| match rest.rest(until, || Ok(false))? {
            true => Ok(()),
            false => Err("too late"),
        }
    }

    #[test]
    fn setting_it_wakes_every_waiter_and_it_stays_set() {
        let token = Token::new(None);
        assert_eq!((token.is_set(), token.remaining()), (false, None));
        thread::scope(|scope| {
            let waiters: Vec<_> = (0..4)
                .map(|_| scope.spawn(|| token.wait_with(within(LONG))))
                .collect();
            while token.waiters().len() < 4 {
                thread::yield_now();
            }
            token.set();
            for waiter in waiters {
                assert_eq!(waiter.join().unwrap(), Ok(()));
            }
        });
        token.set();
        assert_eq!(
            (token.is_set(), token.remaining()),
            (true, Some(Duration::ZERO))
        );
        assert_eq!(token.wait_with(|_| Err("it waited")), Ok(()));
        assert_eq!(token.waiters().len(), 0);
    }

    #[test]
    fn a_deadline_sets_it_and_ends_a_wait() {
        let deadline = Instant::now() + Duration::from_millis(20);
        let token = Token::new(Some(deadline));
        assert!(!token.is_set());
        assert!(token.remaining().unwrap() <= Duration::from_millis(20));
        assert_eq!(token.wait_with(within(LONG)), Ok(()));
        assert!(Instant::now() >= deadline);
        assert!(token.is_set());
        assert_eq!(token.remaining(), Some(Duration::ZERO));
        assert_eq!(token.waiters().len(), 0);
    }

    #[test]
    fn a_waiter_that_gives_up_leaves_the_line() {
        let token = Token::new(Some(Instant::now() + LONG));
        let soon = Duration::from_millis(1);
        assert_eq!(token.wait_with(within(soon)), Err("too late"));
        assert_eq!(token.waiters().len(), 0);
        assert!(!token.is_set());
    }
}
