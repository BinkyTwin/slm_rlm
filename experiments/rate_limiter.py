"""Rate limiter for OpenRouter API calls."""

import time
from collections import deque
from datetime import datetime, timedelta


class RateLimiter:
    """
    Rate limiter for OpenRouter free tier models.
    
    Limits:
    - 20 requests per minute
    - 50 requests per day (< $10 credits)
    - 1000 requests per day (>= $10 credits)
    """
    
    def __init__(
        self,
        requests_per_minute: int = 20,
        requests_per_day: int = 1000,
    ):
        self.rpm = requests_per_minute
        self.rpd = requests_per_day
        
        # Track request timestamps
        self.minute_window: deque = deque()
        self.day_count: int = 0
        self.day_start: datetime = datetime.now()
        
    def wait_if_needed(self) -> float:
        """
        Wait if necessary to respect rate limits.
        
        Returns:
            float: Seconds waited (0 if no wait needed)
        """
        waited = 0.0
        now = time.time()
        current_time = datetime.now()
        
        # Reset daily counter if new day
        if current_time.date() > self.day_start.date():
            self.day_count = 0
            self.day_start = current_time
        
        # Check daily limit
        if self.day_count >= self.rpd:
            raise RateLimitExceeded(
                f"Daily limit of {self.rpd} requests reached. "
                f"Try again tomorrow."
            )
        
        # Clean up requests older than 1 minute
        while self.minute_window and now - self.minute_window[0] > 60:
            self.minute_window.popleft()
        
        # Wait if minute limit reached
        if len(self.minute_window) >= self.rpm:
            oldest = self.minute_window[0]
            sleep_time = 60 - (now - oldest) + 0.1  # Add small buffer
            
            if sleep_time > 0:
                print(f"⏳ Rate limit: waiting {sleep_time:.1f}s...")
                time.sleep(sleep_time)
                waited = sleep_time
                
                # Clean up again after waiting
                now = time.time()
                while self.minute_window and now - self.minute_window[0] > 60:
                    self.minute_window.popleft()
        
        # Record this request
        self.minute_window.append(time.time())
        self.day_count += 1
        
        return waited
    
    def get_status(self) -> dict:
        """Get current rate limit status."""
        now = time.time()
        
        # Clean old entries
        while self.minute_window and now - self.minute_window[0] > 60:
            self.minute_window.popleft()
        
        return {
            "requests_last_minute": len(self.minute_window),
            "requests_today": self.day_count,
            "rpm_limit": self.rpm,
            "rpd_limit": self.rpd,
            "rpm_remaining": self.rpm - len(self.minute_window),
            "rpd_remaining": self.rpd - self.day_count,
        }
    
    def __repr__(self) -> str:
        status = self.get_status()
        return (
            f"RateLimiter("
            f"minute={status['requests_last_minute']}/{self.rpm}, "
            f"day={status['requests_today']}/{self.rpd})"
        )


class RateLimitExceeded(Exception):
    """Raised when rate limit is exceeded."""
    pass


# Singleton instance for shared use
_default_limiter: RateLimiter | None = None


def get_rate_limiter(
    requests_per_minute: int = 20,
    requests_per_day: int = 1000,
) -> RateLimiter:
    """Get or create the default rate limiter instance."""
    global _default_limiter
    
    if _default_limiter is None:
        _default_limiter = RateLimiter(
            requests_per_minute=requests_per_minute,
            requests_per_day=requests_per_day,
        )
    
    return _default_limiter


if __name__ == "__main__":
    # Test the rate limiter
    limiter = RateLimiter(requests_per_minute=5, requests_per_day=100)
    
    print("Testing rate limiter...")
    for i in range(10):
        waited = limiter.wait_if_needed()
        print(f"Request {i+1}: waited {waited:.1f}s | Status: {limiter}")
