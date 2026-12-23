//! A timed wait that ends on time, which is a different one on each system.

use std::io;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Locks a mutex, whether or not a thread panicked while it held it.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Wakes the one thread that waits on it, at a time or when rung.
#[cfg(not(target_os = "macos"))]
pub struct Alarm(std::sync::Condvar);

#[cfg(not(target_os = "macos"))]
impl Alarm {
    /// How far a timed wait on a condition can overrun on Windows: one tick
    /// of the system's timer. The last of a wait is slept there instead,
    /// since Windows times a sleep more finely.
    const COARSE: Duration = Duration::from_millis(if cfg!(windows) { 16 } else { 0 });
    /// The longest sleep, so that a ring is noticed soon.
    const NAP: Duration = Duration::from_millis(2);

    #[expect(clippy::unnecessary_wraps, reason = "making one can fail on macOS")]
    pub fn new() -> io::Result<Self> {
        Ok(Self(std::sync::Condvar::new()))
    }

    /// Unlocks `mutex`, waits, and locks it again. It ends after `left`, or
    /// when the alarm rings, or early for no reason.
    pub fn wait<'a, T>(
        &self,
        mutex: &'a Mutex<T>,
        held: MutexGuard<'a, T>,
        left: Duration,
    ) -> MutexGuard<'a, T> {
        if left > Self::COARSE {
            let waited = self.0.wait_timeout(held, left - Self::COARSE);
            waited.unwrap_or_else(PoisonError::into_inner).0
        } else {
            drop(held);
            std::thread::sleep(left.min(Self::NAP));
            lock(mutex)
        }
    }

    /// Ends the wait of the thread that is waiting, if one is.
    pub fn ring(&self) {
        self.0.notify_one();
    }
}

/// Wakes the one thread that waits on it, at a time or when rung.
///
/// macOS saves power by ending most timed waits late, by 70 ms at times.
/// A kernel timer marked as critical is let off.
#[cfg(target_os = "macos")]
pub struct Alarm(nix::sys::event::Kqueue);

#[cfg(target_os = "macos")]
impl Alarm {
    const RING: usize = 0;
    const TIMER: usize = 1;
    /// `NOTE_CRITICAL` from `sys/event.h`, which nix does not name.
    const CRITICAL: u32 = 0x20;
    /// The longest wait, well within what the kernel can count.
    const LONGEST: Duration = Duration::from_secs(3600);

    pub fn new() -> io::Result<Self> {
        use nix::sys::event::{EvFlags, EventFilter, FilterFlag, KEvent, Kqueue};
        let queue = Kqueue::new()?;
        let ring = KEvent::new(
            Self::RING,
            EventFilter::EVFILT_USER,
            EvFlags::EV_ADD | EvFlags::EV_CLEAR,
            FilterFlag::empty(),
            0,
            0,
        );
        queue.kevent(&[ring], &mut [], None)?;
        Ok(Self(queue))
    }

    /// Unlocks `mutex`, waits, and locks it again. It ends after `left`, or
    /// when the alarm rings, or early for no reason.
    pub fn wait<'a, T>(
        &self,
        mutex: &'a Mutex<T>,
        held: MutexGuard<'a, T>,
        left: Duration,
    ) -> MutexGuard<'a, T> {
        use nix::sys::event::{EvFlags, EventFilter, FilterFlag, KEvent};
        // A ring between here and the wait is kept, and ends it at once.
        drop(held);
        let nanos = left.min(Self::LONGEST).as_nanos();
        let timer = KEvent::new(
            Self::TIMER,
            EventFilter::EVFILT_TIMER,
            EvFlags::EV_ADD | EvFlags::EV_ONESHOT,
            FilterFlag::NOTE_NSECONDS | FilterFlag::from_bits_retain(Self::CRITICAL),
            isize::try_from(nanos).unwrap_or(isize::MAX),
            0,
        );
        // Which event came does not matter, and a signal ends it early.
        let _ = self.0.kevent(&[timer], &mut [timer], None);
        lock(mutex)
    }

    /// Ends the wait of the thread that is waiting, or the next one.
    pub fn ring(&self) {
        use nix::sys::event::{EvFlags, EventFilter, FilterFlag, KEvent};
        let ring = KEvent::new(
            Self::RING,
            EventFilter::EVFILT_USER,
            EvFlags::empty(),
            FilterFlag::NOTE_TRIGGER,
            0,
            0,
        );
        let _ = self.0.kevent(&[ring], &mut [], None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Instant;

    const HOUR: Duration = Duration::from_secs(3600);

    #[test]
    fn a_wait_does_not_end_long_before_its_time() -> io::Result<()> {
        let (alarm, mutex) = (Alarm::new()?, Mutex::new(()));
        let (start, left) = (Instant::now(), Duration::from_millis(30));
        let mut held = lock(&mutex);
        let mut waits = 0;
        while start.elapsed() < left {
            held = alarm.wait(&mutex, held, left.saturating_sub(start.elapsed()));
            waits += 1;
        }
        // Windows naps through the last of it. A wait that never waited
        // would go round many thousands of times.
        assert!(waits < 100, "{waits}");
        Ok(())
    }

    #[test]
    fn a_ring_ends_a_wait() -> io::Result<()> {
        let (alarm, rung) = (Alarm::new()?, Mutex::new(false));
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut held = lock(&rung);
                while !*held {
                    held = alarm.wait(&rung, held, HOUR);
                }
            });
            *lock(&rung) = true;
            alarm.ring();
        });
        Ok(())
    }
}
