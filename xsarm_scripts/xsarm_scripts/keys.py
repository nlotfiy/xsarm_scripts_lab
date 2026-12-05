"""Single key presses from the terminal, for the fine-tuning tools."""

import os
import sys


class Keys:
    """
    Single key presses from the terminal, without Enter (cbreak mode: Ctrl+C still works).
    Without a terminal (input piped in), the characters of the input are the keys.
    """

    def __init__(self, stream=sys.stdin):
        self.stream = stream
        self.fd = stream.fileno()
        self.tty = os.isatty(self.fd)
        self._saved = None

    def __enter__(self):
        if self.tty:
            import termios
            import tty
            self._saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self._saved is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved)

    def read(self):
        """The next key; raises EOFError at the end of piped input."""
        data = os.read(self.fd, 1)
        if not data:
            raise EOFError
        return data.decode(errors='ignore')

    def drop_pending(self):
        """Forget keys pressed while the arm was moving."""
        if self.tty:
            import termios
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def line(self, prompt):
        """Read a whole line (with Enter), e.g. numbers; raises EOFError at the end of input."""
        print(prompt, end='', flush=True)
        if self.tty:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved)
        try:
            chars = []
            while True:
                c = self.read()
                if c == '\n':
                    return ''.join(chars)
                chars.append(c)
        finally:
            if self.tty:
                import tty
                tty.setcbreak(self.fd)
