//! The pair of sockets through which a thread wakes an event loop.

use std::io;

/// One end. Windows has no Unix sockets.
#[cfg(unix)]
pub type Socket = std::os::unix::net::UnixStream;
#[cfg(windows)]
pub type Socket = std::net::TcpStream;

/// Makes two sockets, each of which reads what the other writes. Neither
/// ever blocks.
pub fn socket_pair() -> io::Result<(Socket, Socket)> {
    let (read, write) = connect()?;
    read.set_nonblocking(true)?;
    write.set_nonblocking(true)?;
    Ok((read, write))
}

#[cfg(unix)]
fn connect() -> io::Result<(Socket, Socket)> {
    Socket::pair()
}

#[cfg(windows)]
fn connect() -> io::Result<(Socket, Socket)> {
    let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))?;
    let write = Socket::connect(listener.local_addr()?)?;
    let (read, peer) = listener.accept()?;
    // Any program on the computer could have connected first.
    if peer != write.local_addr()? {
        return Err(io::ErrorKind::ConnectionRefused.into());
    }
    write.set_nodelay(true)?;
    Ok((read, write))
}

/// Another handle to the socket, for Python to own.
pub fn handle(socket: &Socket) -> io::Result<u64> {
    let socket = socket.try_clone()?;
    #[cfg(unix)]
    let handle = u64::from(std::os::fd::IntoRawFd::into_raw_fd(socket).unsigned_abs());
    #[cfg(windows)]
    let handle = std::os::windows::io::IntoRawSocket::into_raw_socket(socket);
    Ok(handle)
}
