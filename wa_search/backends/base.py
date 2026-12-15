"""What every synthesis backend provides.

A backend turns one prepared design into tool results. The sweep machinery
(slurm/) decides what to build and where; it asks the backend only how:

    job = backend.prepare(model, build_dir, target, options)   on the login node
    backend.run(job)                                            in a job slot
    raw = backend.parse_report(build_dir)                       the tool's own report
    backend.is_good(raw); backend.normalize(raw, target)        wa_search/report.py

`licensed` says whether each running design holds a license seat. The job
planner (slurm/plan.py) caps concurrent slots at the seat count for backends
where it is True.
"""

from abc import ABC, abstractmethod

from wa_search import report


class Backend(ABC):
    name = ""              # key in slurm/targets.json "backend" and in report.py
    licensed = False       # one license seat per running design?

    @abstractmethod
    def prepare(self, model, build_dir, target, options=None):
        """Write what run() needs under build_dir; return a JSON-serialisable job."""

    @abstractmethod
    def run(self, job):
        """Run the tool for one job. Raises when the tool fails."""

    @abstractmethod
    def parse_report(self, build_dir):
        """The tool's own report as a dict, or None when there is nothing to read."""

    def is_good(self, raw):
        return raw is not None and report.is_good(raw, self.name)

    def normalize(self, raw, target=None):
        return report.normalize(raw or {}, self.name, target)
