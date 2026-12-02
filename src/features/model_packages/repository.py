import json
import sqlite3
from typing import Any, Dict, List, Optional

from src.features.model_packages.records import ModelPackage
from src.platform.database import get_cursor
from src.platform.database.rows import now_iso
from src.platform.util.ids import generate_ulid


class ModelPackageNameTaken(Exception):
    pass


class ModelPackageRepository:
    def create(self, name: str, description: str, items: List[Dict[str, Any]]) -> ModelPackage:
        package_id = generate_ulid()
        stamp = now_iso()
        try:
            with get_cursor() as cursor:
                cursor.execute(
                    "INSERT INTO model_packages (id, name, description, items, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (package_id, name, description, json.dumps(items), stamp, stamp),
                )
        except sqlite3.IntegrityError as exc:
            raise ModelPackageNameTaken(name) from exc
        return self.get_by_id(package_id)

    def update(self, package_id: str, name: str, description: str, items: List[Dict[str, Any]]) -> Optional[ModelPackage]:
        try:
            with get_cursor() as cursor:
                cursor.execute(
                    "UPDATE model_packages SET name = ?, description = ?, items = ?, updated_at = ? WHERE id = ?",
                    (name, description, json.dumps(items), now_iso(), package_id),
                )
                if cursor.rowcount == 0:
                    return None
        except sqlite3.IntegrityError as exc:
            raise ModelPackageNameTaken(name) from exc
        return self.get_by_id(package_id)

    def get_by_id(self, package_id: str) -> Optional[ModelPackage]:
        with get_cursor() as cursor:
            cursor.execute("SELECT * FROM model_packages WHERE id = ?", (package_id,))
            row = cursor.fetchone()
            return ModelPackage.from_row(row) if row else None

    def list_all(self) -> List[ModelPackage]:
        with get_cursor() as cursor:
            cursor.execute("SELECT * FROM model_packages ORDER BY name COLLATE NOCASE, id")
            return [ModelPackage.from_row(row) for row in cursor.fetchall()]

    def delete(self, package_id: str) -> bool:
        with get_cursor() as cursor:
            cursor.execute("DELETE FROM model_packages WHERE id = ?", (package_id,))
            return cursor.rowcount > 0
