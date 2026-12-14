import logging
from threading import Lock
from time import monotonic

from steadyvec.backup import Backup
from steadyvec.models import EmbeddingModel
from steadyvec.outage import is_outage
from steadyvec.providers import connect

log = logging.getLogger("steadyvec")


class Vectors(list):
    """A plain list of vectors that also says which model made them, and whether they were translated."""

    def __init__(self, vectors, model, translated):
        super().__init__(vectors.tolist())
        self.model = model
        self.translated = translated


class Embedder:
    """Calls the main model, and switches to the backup while the main model is down.

    main, backup and translator take the same values as in Backup. timeout is for a main model called by name; your
    own function should set its own. After a failure the main model is left alone for retry_after seconds, then the
    next call tries it again. Pass outage to decide for yourself which errors should switch.
    """

    def __init__(self, main, backup=None, translator=None, *, timeout=10, retry_after=60, outage=is_outage):
        self.backup = Backup(main, backup, translator)
        self.main = main if isinstance(main, EmbeddingModel) else connect(main, timeout=timeout)
        self.retry_after = retry_after
        self.outage = outage
        self.retry_at = None
        self.lock = Lock()

    def __call__(self, texts):
        if not self.should_try_main():
            try:
                return self.call_backup(texts)
            except Exception as error:
                log.warning("Backup %s failed, trying %s again: %s", self.backup.embed.name, self.main.name, error)
                return self.call_main(texts)
        try:
            return self.call_main(texts)
        except Exception as main_error:
            if not self.outage(main_error):
                raise
            log.warning("%s failed, switching to %s: %s", self.main.name, self.backup.embed.name, main_error)
            with self.lock:
                self.retry_at = monotonic() + self.retry_after
            try:
                return self.call_backup(texts)
            except Exception as backup_error:
                # Your code already handles the main model's errors, so that is the one to raise.
                raise main_error from backup_error

    def should_try_main(self):
        with self.lock:
            if self.retry_at is None:
                return True
            if monotonic() < self.retry_at:
                return False
            # Only this call tries the main model. The others stay on the backup until it answers.
            self.retry_at = monotonic() + self.retry_after
            return True

    def call_main(self, texts):
        vectors = self.main(texts)
        with self.lock:
            if self.retry_at is not None:
                log.warning("%s is working again", self.main.name)
                self.retry_at = None
        return Vectors(vectors, self.main.name, translated=False)

    def call_backup(self, texts):
        return Vectors(self.backup(texts), self.backup.embed.name, translated=self.backup.translate is not None)
