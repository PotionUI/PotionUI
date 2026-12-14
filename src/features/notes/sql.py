from typing import Any, List, Optional, Tuple


def note_conditions(open_only: bool = False, tag: Optional[str] = None, alias: str = "n") -> Tuple[List[str], List[Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if open_only:
        clauses.append(f"{alias}.status = 'open'")
    if tag:
        clauses.append(f"EXISTS (SELECT 1 FROM json_each({alias}.tags) WHERE value = ?)")
        params.append(tag)
    return clauses, params


def generation_has_note(
    generation_ref: str, owner_ref: str, open_only: bool = False, tag: Optional[str] = None
) -> Tuple[str, List[Any]]:
    clauses, params = note_conditions(open_only, tag)
    clauses = [f"n.generation_id = {generation_ref}", f"n.owner_user_id = {owner_ref}", *clauses]
    return f"EXISTS (SELECT 1 FROM generation_notes n WHERE {' AND '.join(clauses)})", params
