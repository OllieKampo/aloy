//! A sleep that ends on time, which is a different one on each system.

use std::time::Duration;

/// Ends the sleeps of one thread on time.
#[cfg(not(target_os = "macos"))]
pub(crate) struct Alarm;

#[cfg(not(target_os = "macos"))]
impl Alarm {
    /// How far a parked thread can oversleep on Windows: one tick of the
    /// system's timer. The last of a sleep is taken in naps there instead,
    /// since Windows times those more finely.
    const COARSE: Duration = Duration::from_millis(if cfg!(windows) { 16 } else { 0 });
    /// The longest nap, since a thread that naps is not woken early.
    const NAP: Duration = Duration::from_millis(1);

    #[expect(clippy::unnecessary_wraps, reason = "making one can fail on macOS")]
    pub(crate) fn new() -> Option<Self> {
        Some(Self)
    }

    /// Sleeps for `left`, or until the thread is unparked, or for less.
    /// `due` is how long it is until it must be awake, and no less.
    pub(crate) fn sleep(&self, left: Duration, due: Duration) {
        match due.checked_sub(Self::COARSE) {
            Some(early) if !early.is_zero() => std::thread::park_timeout(left.min(early)),
            _ => std::thread::sleep(left.min(Self::NAP)),
        }
    }

    /// Ends the thread's sleep. Unparking it is enough.
    #[expect(clippy::unused_self, reason = "macOS needs it")]
    pub(crate) fn ring(&self) {}
}

/// Ends the sleeps of one thread on time.
///
/// macOS saves power by ending most timed sleeps late, by 70 ms at times.
/// A kernel timer marked as critical is let off. A virtual Mac can still be
/// late to wake a processor that has been idle, and is so less often if the
/// sleep was short. So a long sleep ends early, and a short one follows it.
#[cfg(target_os = "macos")]
pub(crate) struct Alarm(nix::sys::event::Kqueue);

#[cfg(target_os = "macos")]
impl Alarm {
    const RING: usize = 0;
    const TIMER: usize = 1;
    /// `NOTE_CRITICAL` from `sys/event.h`, which nix does not name.
    const CRITICAL: u32 = 0x20;
    /// The longest sleep, well within what the kernel can count.
    const LONGEST: Duration = Duration::from_secs(3600);
    /// How much of a sleep is left for the short one at its end.
    const LAST: Duration = Duration::from_millis(5);

    /// Makes an alarm, unless the program has too many files open. A sleep
    /// without one is late, which is better than none.
    pub(crate) fn new() -> Option<Self> {
        use nix::sys::event::{EvFlags, EventFilter, FilterFlag, KEvent, Kqueue};
        let queue = Kqueue::new().ok()?;
        let ring = KEvent::new(
            Self::RING,
            EventFilter::EVFILT_USER,
            EvFlags::EV_ADD | EvFlags::EV_CLEAR,
            FilterFlag::empty(),
            0,
            0,
        );
        queue.kevent(&[ring], &mut [], None).ok()?;
        Some(Self(queue))
    }

    /// Sleeps for `left`, or until the alarm rings, or for less. `due` is
    /// how long it is until the thread must be awake, and no less.
    pub(crate) fn sleep(&self, left: Duration, due: Duration) {
        use nix::sys::event::{EvFlags, EventFilter, FilterFlag, KEvent};
        let left = match due.checked_sub(Self::LAST) {
            Some(early) if !early.is_zero() => left.min(early),
            _ => left,
        };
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
    }

    /// Ends the thread's sleep, or its next one.
    pub(crate) fn ring(&self) {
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
