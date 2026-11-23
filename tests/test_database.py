"""SQLite 层的 schema 迁移与读回。

本文件里的绝大部分用例围绕**一个具体的崩溃**展开：

    ``CREATE TABLE IF NOT EXISTS`` 对**已存在**的库是空操作。老部署里的
    ``data/inspection.db`` 可能缺少后来追加的列，而 ``insert_inspection()`` 是照
    ``record.to_dict()`` 动态拼 INSERT 的 —— 升级后第一次检测必然抛

        sqlite3.OperationalError: table inspections has no column named ...

光改建表语句只能覆盖全新部署。``_SCHEMA_MIGRATIONS`` + ``_migrate_schema``
就是补老库的那条路，所以它必须被真正测到。

``data/`` 下当前没有 ``.db`` 文件（版本库里不该有），所以旧库只能在临时目录里
按**上一版的建表语句**合成。合成用的列清单是写死的字面量 —— 不能从
``_SCHEMA_MIGRATIONS`` 反推，那样就变成自证了。
"""

import sqlite3
import types

import pytest

from data.database import _SCHEMA_MIGRATIONS, InspectionDatabase
from data.models import InspectionRecord

# 上一版的建表语句（基准 schema）。刻意写死，模拟真实升级场景。
_LEGACY_COLUMNS = (
    "board_id", "overall_score", "ok_ng",
    "roughness_uniformity", "roughness_std", "direction_consistency",
    "oxidation_percentage", "embedding_count", "unroughened_percentage",
    "defect_count", "warnings",
    "image_path", "result_image_path", "heatmap_path", "inspection_time",
)

_LEGACY_SCHEMA = """
CREATE TABLE inspections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    board_id        TEXT DEFAULT '',
    overall_score   REAL DEFAULT 0.0,
    ok_ng           INTEGER DEFAULT 1,
    roughness_uniformity REAL DEFAULT 0.0,
    roughness_std   REAL DEFAULT 0.0,
    direction_consistency REAL DEFAULT 0.0,
    oxidation_percentage REAL DEFAULT 0.0,
    embedding_count INTEGER DEFAULT 0,
    unroughened_percentage REAL DEFAULT 0.0,
    defect_count    INTEGER DEFAULT 0,
    warnings        TEXT DEFAULT '',
    image_path      TEXT DEFAULT '',
    result_image_path TEXT DEFAULT '',
    heatmap_path    TEXT DEFAULT '',
    inspection_time TEXT DEFAULT ''
);
CREATE TABLE defects (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id   INTEGER NOT NULL,
    defect_type     TEXT NOT NULL,
    area_pixels     INTEGER DEFAULT 0,
    area_mm2        REAL DEFAULT 0.0,
    centroid_x      REAL DEFAULT 0.0,
    centroid_y      REAL DEFAULT 0.0,
    bbox_x1         INTEGER DEFAULT 0,
    bbox_y1         INTEGER DEFAULT 0,
    bbox_x2         INTEGER DEFAULT 0,
    bbox_y2         INTEGER DEFAULT 0,
    severity        REAL DEFAULT 0.0,
    confidence      REAL DEFAULT 0.0
);
"""


def _columns_of(path: str) -> set:
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute("PRAGMA table_info(inspections)")}
    finally:
        conn.close()


@pytest.fixture
def legacy_db(tmp_path) -> str:
    """一个"升级前"的库，里面已经有一条历史检测记录。"""
    path = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(path)
    conn.executescript(_LEGACY_SCHEMA)
    conn.execute(
        "INSERT INTO inspections "
        "(board_id, overall_score, ok_ng, warnings, inspection_time) "
        "VALUES (?, ?, ?, ?, ?)",
        ("OLD-001", 77.5, 1, "历史记录", "2026-01-01T00:00:00"),
    )
    conn.commit()
    conn.close()
    return path


# ============================================================================
# 迁移
# ============================================================================

class TestSchemaMigration:
    """`_migrate_schema` 必须把老库补齐，且不伤已有数据。"""

    def test_legacy_columns_and_migrations_are_disjoint(self):
        """迁移清单只准追加新列，不准重复声明老列。

        重复会让 ``ALTER TABLE ADD COLUMN`` 在已补齐的库上二次执行时抛错。
        """
        migrated = {column for column, _ in _SCHEMA_MIGRATIONS}

        assert migrated & set(_LEGACY_COLUMNS) == set()

    def test_first_migration_reports_the_added_count(self, legacy_db):
        """返回值是"本次补了几列"，可用来打日志。

        绕过 ``__init__``（它已经跑过一次迁移），单独调一次拿到首个返回值。
        """
        db = InspectionDatabase.__new__(InspectionDatabase)
        db.db_path = legacy_db
        db._conn = None
        try:
            assert db._migrate_schema() == len(_SCHEMA_MIGRATIONS)
        finally:
            db.close()

    def test_migration_is_idempotent(self, legacy_db):
        """重复调用无副作用、不抛错、不重复加列。"""
        db = InspectionDatabase(legacy_db)
        try:
            assert db._migrate_schema() == 0
            assert db._migrate_schema() == 0
            assert db._migrate_schema() == 0
        finally:
            db.close()

        assert set(_LEGACY_COLUMNS) | {c for c, _ in _SCHEMA_MIGRATIONS} <= \
               _columns_of(legacy_db)

    def test_fresh_database_needs_no_migration(self, tmp_path):
        """全新库由 CREATE TABLE 一次建全，迁移应当是空转。"""
        db = InspectionDatabase(str(tmp_path / "fresh.db"))
        try:
            assert db._migrate_schema() == 0
        finally:
            db.close()

    def test_legacy_rows_survive_the_migration(self, legacy_db):
        """ALTER TABLE ADD COLUMN 是就地加列，老数据必须原样还在。"""
        db = InspectionDatabase(legacy_db)
        try:
            record = db.get_inspection(1)
        finally:
            db.close()

        assert record is not None
        assert record.board_id == "OLD-001"
        assert record.overall_score == pytest.approx(77.5)
        assert record.ok_ng is True
        assert record.warnings == "历史记录"
        assert record.inspection_time == "2026-01-01T00:00:00"

    def test_schema_and_migrations_cover_every_record_field(self, tmp_path):
        """通用不变式：``to_dict()`` 里的每个键都必须有对应的列。

        这条比逐列断言更有价值 —— 它挡的是**将来**新增字段时忘了改建表语句
        的情形。
        """
        db = InspectionDatabase(str(tmp_path / "fresh.db"))
        try:
            columns = {row[1] for row in db._conn.execute(
                "PRAGMA table_info(inspections)"
            )}
        finally:
            db.close()

        missing = set(InspectionRecord().to_dict()) - columns
        assert missing == set(), f"这些字段没有对应的列，插入时会炸：{sorted(missing)}"


# ============================================================================
# 从 QualityReport 构造
# ============================================================================

class TestFromQualityReport:
    """``from_quality_report`` 对老 report 对象要向后兼容。"""

    @staticmethod
    def _legacy_report():
        """一个 report 对象 —— 模拟反序列化出来的旧对象。"""
        return types.SimpleNamespace(
            board_id="LEGACY-001",
            overall_score=71.0,
            ok_ng=True,
            roughness_uniformity=80.0,
            roughness_std=12.0,
            direction_consistency=0.75,
            oxidation_percentage=1.5,
            embedding_count=3,
            unroughened_percentage=0.5,
            warnings=["粗糙度偏低"],
            timestamp="2026-01-02T03:04:05",
        )

    def test_legacy_report_still_maps_the_original_fields(self):
        """回退逻辑不能影响原有字段的搬运。"""
        record = InspectionRecord.from_quality_report(
            self._legacy_report(), image_path="/tmp/a.png", defect_count=7
        )

        assert record.board_id == "LEGACY-001"
        assert record.overall_score == pytest.approx(71.0)
        assert record.oxidation_percentage == pytest.approx(1.5)
        assert record.embedding_count == 3
        assert record.warnings == "粗糙度偏低"
        assert record.image_path == "/tmp/a.png"
        assert record.defect_count == 7
        assert record.inspection_time == "2026-01-02T03:04:05"
