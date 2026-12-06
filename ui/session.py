"""Per-WebSocket presentation state, never a source of backend authority."""
from dataclasses import dataclass, field
from threading import RLock, Thread
from uuid import uuid4


@dataclass(frozen=True, repr=False)
class Ticket:
    session: str
    epoch: int
    token: str
    role: str


@dataclass(repr=False)
class Session:
    identity: str = field(default_factory=lambda: uuid4().hex)
    epoch: int = 0
    token: str | None = None
    role: str | None = None
    result: dict | None = None
    question: str = ''
    display_identity: str | None = None
    pending: bool = False
    error: bool = False
    needs_reset: bool = False
    _lock: object = field(default_factory=RLock, repr=False)

    def clear(self):
        with self._lock:
            self.epoch += 1
            self.token = self.role = self.result = None
            self.question = ''
            self.display_identity = None
            self.pending = self.error = False
            self.needs_reset = True

    def enter(self, token, role):
        # Clear BEFORE any network call, even when the new identity is denied.
        with self._lock:
            self.clear()
            self.token, self.role = token, role
            return self.ticket()

    def ticket(self):
        with self._lock:
            return Ticket(self.identity, self.epoch, self.token, self.role)

    def current(self, ticket):
        return ticket == self.ticket() and self.token is not None

    def commit(self, ticket, result, question):
        with self._lock:
            if not self.current(ticket):
                return False
            if self.display_identity is not None and result.get('display_identity') != self.display_identity:
                self.result = None
                self.pending = False
                self.error = True
                return False
            self.result, self.question = result, question
            self.pending = self.error = False
            return True

    def fail(self, ticket):
        with self._lock:
            if self.current(ticket):
                self.clear()

    def identify(self, ticket, subject):
        with self._lock:
            if not self.current(ticket):
                return False
            if self.display_identity is not None and self.display_identity != subject:
                self.clear()
                return False
            self.display_identity = subject
            return True

    def start(self, work, question):
        """No global executor/cache. UI remains responsive while this bounded call runs."""
        with self._lock:
            self.epoch += 1
            ticket = self.ticket()
            self.result = None
            self.question = question
            self.pending, self.error = True, False

        def run():
            try:
                result = work(ticket)
                self.commit(ticket,result,question)
            except Exception as error:
                with self._lock:
                    if self.current(ticket):
                        if getattr(error,'status',None) in (401,403):
                            self.clear()
                        self.pending = False
                        self.result = None
                        self.error = True
        Thread(target=run,daemon=True,name='askpolicy-session-request').start()
