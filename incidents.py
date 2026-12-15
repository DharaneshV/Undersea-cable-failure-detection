"""Per-stream incident confirmation and recovery."""


class IncidentTracker:
    def __init__(self):
        self.active = None
        self.pending = None
        self.count = 0

    def update(self, diagnosis, *, critical=False):
        """Return True only when opening a new incident or changing diagnosis."""
        if diagnosis == self.active:
            self.pending = None
            self.count = 0
            return False
        if diagnosis != self.pending:
            self.pending = diagnosis
            self.count = 0
        self.count += 1
        # Allow a brief dropout. Require stronger evidence for a change of type.
        required = 3 if self.active and diagnosis else 2
        if self.count < required and not (critical and self.active is None):
            return False
        self.active = diagnosis
        self.pending = None
        self.count = 0
        return diagnosis is not None
