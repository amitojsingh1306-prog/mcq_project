"""
pfa_store.py
In-memory PFAStore — drop-in replacement while a real DB is wired up.

A production version would swap get_score / save_score for SQL queries
against the pfa_scores table defined in the implementation guide.

Fix in v2.2:
  - All internal dict keys now use `dimension_type.value` (e.g. "subject")
    instead of `str(dimension_type)` (which produces the unintended string
    "DimensionType.SUBJECT"). This makes keys consistent with the .value
    strings used in API responses and the profile endpoint, so lookups
    always match across the whole system.
  - Added `get_all_scores()` utility for debugging/migration.
"""

from typing import Dict, List, Optional, Tuple

from pfa_models import DimensionType, PFAScore


class InMemoryPFAStore:
    """
    Thread-unsafe in-memory store.  Sufficient for a single-user Flask
    prototype running inside a session; replace with a PostgreSQL backend
    for production.

    Key schema: (student_id, dimension_type.value, dimension_value)
    e.g.        ("student_42", "subject", "Pharmacology")
    """

    def __init__(self) -> None:
        # { (student_id, dim_type_value, dim_value): PFAScore }
        self._data: Dict[Tuple[str, str, str], PFAScore] = {}

    # ------------------------------------------------------------------
    # Internal key helper
    # ------------------------------------------------------------------

    @staticmethod
    def _key(student_id: str, dimension_type: DimensionType, dimension_value: str) -> Tuple[str, str, str]:
        """
        Build the dict key.  Always uses dimension_type.value so the string
        stored ("subject", "organ_system", …) matches what the API and
        profile endpoint emit — avoiding silent lookup mismatches.
        """
        return (student_id, dimension_type.value, dimension_value)

    # ------------------------------------------------------------------
    # Core CRUD
    # ------------------------------------------------------------------

    def get_score(
        self,
        student_id: str,
        dimension_type: DimensionType,
        dimension_value: str,
    ) -> Optional[PFAScore]:
        """Return the stored score or None (cold-start)."""
        return self._data.get(self._key(student_id, dimension_type, dimension_value))

    def save_score(self, score: PFAScore) -> None:
        """Upsert a score record."""
        key = self._key(score.student_id, score.dimension_type, score.dimension_value)
        self._data[key] = score

    def get_student_scores(self, student_id: str) -> List[PFAScore]:
        """Return all dimension scores for one student."""
        return [s for s in self._data.values() if s.student_id == student_id]

    def get_student_profile(self, student_id: str) -> Dict[str, List[PFAScore]]:
        """
        Return scores grouped by dimension_type for one student.

        Keys are dimension_type.value strings ("subject", "organ_system", …)
        which now match the internal key scheme and all API response fields.
        """
        scores = self.get_student_scores(student_id)
        profile: Dict[str, List[PFAScore]] = {}
        for s in scores:
            profile.setdefault(s.dimension_type.value, []).append(s)
        return profile

    def get_all_scores(self) -> List[PFAScore]:
        """Return every score across all students (debug / migration utility)."""
        return list(self._data.values())

    def clear_student(self, student_id: str) -> None:
        """Remove all scores for a student (e.g. on session reset)."""
        keys_to_delete = [k for k in self._data if k[0] == student_id]
        for k in keys_to_delete:
            del self._data[k]
