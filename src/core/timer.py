import time

class Timer:
    def __init__(self):
        self._start = None
        self._elapsed = 0.0

    def start(self):
        """Start or resume the timer."""
        if self._start is None:
            self._start = time.perf_counter()

    def stop(self):
        """Stop (pause) the timer and accumulate the elapsed time."""
        if self._start is not None:
            self._elapsed += time.perf_counter() - self._start
            self._start = None
        return self._elapsed

    def pause(self):
        self.stop()

    def reset(self):
        """Reset the timer to zero."""
        self._start = None
        self._elapsed = 0.0

    @property
    def elapsed(self):
        """Get the total elapsed time in seconds."""
        if self._start is not None:
            return self._elapsed + (time.perf_counter() - self._start)
        return self._elapsed

    @property
    def elapsed_ms(self):
        """
        Returns the total elapsed time in milliseconds (ms).
        1 second = 1000 ms
        """
        return self.elapsed * 1000.0

    @property
    def elapsed_us(self):
        """
        Returns the total elapsed time in microseconds (µs).
        1 second = 1,000,000 µs
        """
        return self.elapsed * 1_000_000.0
    
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    @classmethod
    def measure(cls, func):
        """
        Decorator that times the function's execution and prints
        the elapsed time after the function returns.
        """
        def wrapper(*args, **kwargs):
            timer = cls()
            timer.start()
            try:
                return func(*args, **kwargs)
            finally:
                timer.stop()
                print(f"{func.__name__} took {timer.elapsed:.6f} seconds")
        return wrapper
