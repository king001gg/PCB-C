"""导出层的**列契约**。

`data/export.py` 在改动前是 0% 覆盖。它最容易出的错不是崩溃，是**静默错位**：

    下游若有按列号解析 CSV 的脚本，列顺序一变，"氧化面积"就会读到
    别的指标的值 —— 不报错，只是数据全错。

所以本文件的核心不是"能导出"，而是：

  1. 11 列的**名字与顺序**逐字不变（列契约）；
  2. 表头与数据**逐列对齐**（Excel 的表头在 `headers` 列表、数据在
     `ws.cell(column=N)` 里各写一遍，两处顺序写反就会错位）。

第 2 条是这里最值钱的一条 —— 两处顺序都是手写的，没有任何机制保证它们一致。

Excel 与 PDF 依赖 openpyxl / fpdf2，本环境两者都没装。Excel 走一个**记录型
假库**来测对齐（真库在的话也跑同一套断言，见 `TestRealOpenpyxl`）。
"""

import collections
import csv
import json
import sys
import types

import pytest

from core.defects import Defect
from core.quality import QualityReport
from data.export import export_csv, export_excel, export_json, export_pdf


#: 导出 CSV 的 11 列，**顺序即契约**。
LEGACY_CSV_COLUMNS = (
    "board_id", "timestamp", "overall_score", "ok_ng",
    "roughness_uniformity", "roughness_std",
    "direction_consistency", "oxidation_percentage",
    "embedding_count", "unroughened_percentage",
    "warnings",
)


def _report(**overrides) -> QualityReport:
    """一份默认值明确的报告，便于逐列断言。"""
    base = dict(
        board_id="B-001",
        timestamp="2026-09-20T10:00:00",
        overall_score=82.5,
        ok_ng=True,
        roughness_uniformity=90.0,
        roughness_std=0.1234,
        direction_consistency=0.8123,
        oxidation_percentage=1.25,
        embedding_count=3,
        unroughened_percentage=0.5,
        warnings=["粗糙度偏低"],
    )
    base.update(overrides)
    return QualityReport(**base)


@pytest.fixture
def csv_rows(tmp_path):
    """导出 CSV 再读回来，返回 ``(表头, 第一行)``。"""
    def _run(reports):
        path = tmp_path / "report.csv"
        export_csv(reports, str(path))
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        return rows[0], rows[1]
    return _run


# ============================================================================
# CSV 列契约
# ============================================================================

class TestCsvColumnContract:

    def test_header_matches_the_contract(self, csv_rows):
        header, _ = csv_rows([_report()])

        assert tuple(header) == LEGACY_CSV_COLUMNS

    def test_legacy_prefix_is_untouched(self, csv_rows):
        """11 列逐字、逐序不变 —— 这是本文件存在的理由。"""
        header, _ = csv_rows([_report()])

        assert tuple(header[:len(LEGACY_CSV_COLUMNS)]) == LEGACY_CSV_COLUMNS

    def test_legacy_values_line_up_too(self, csv_rows):
        """每列的值都不能错位。"""
        header, row = csv_rows([_report()])
        by_name = dict(zip(header, row))

        assert by_name["board_id"] == "B-001"
        assert by_name["ok_ng"] == "1"
        assert by_name["oxidation_percentage"] == "1.25"
        assert by_name["embedding_count"] == "3"
        assert by_name["warnings"] == "粗糙度偏低"

    def test_header_can_be_suppressed(self, tmp_path):
        path = tmp_path / "no_header.csv"
        export_csv([_report()], str(path), include_header=False)

        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))

        assert len(rows) == 1

    def test_empty_report_list_produces_header_only(self, tmp_path):
        path = tmp_path / "empty.csv"
        export_csv([], str(path))

        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))

        assert len(rows) == 1
        assert tuple(rows[0]) == LEGACY_CSV_COLUMNS


# ============================================================================
# Excel 列对齐（用记录型假 openpyxl）
# ============================================================================

class _FakeCell:
    def __init__(self, row: int, column: int):
        self.row = row
        self.column = column
        self.value = None
        self.font = None
        self.fill = None
        self.column_letter = _col_letter(column)


class _FakeDim:
    width = 0


class _FakeWorksheet:
    """只记录 ``cell(row, column, value)`` 的调用，不做任何 Excel 的事。"""

    def __init__(self, title: str):
        self.title = title
        self.cells = {}
        # 真 openpyxl 的 column_dimensions 是 DimensionHolder，缺键时自建条目。
        # 用 defaultdict 模拟这一行为 —— `export_excel` 的自动列宽依赖它。
        self.column_dimensions = collections.defaultdict(_FakeDim)

    def cell(self, row, column, value=None):
        key = (row, column)
        cell = self.cells.get(key)
        if cell is None:
            cell = _FakeCell(row, column)
            self.cells[key] = cell
        if value is not None:      # 显式传 None = 留空，保持 None
            cell.value = value
        return cell

    def value_at(self, row: int, column: int):
        cell = self.cells.get((row, column))
        return None if cell is None else cell.value

    def row_values(self, row: int, width: int) -> list:
        return [self.value_at(row, c) for c in range(1, width + 1)]

    def header_values(self) -> list:
        """第 1 行里所有有值的单元格（表头是连续写的，取最大列号即可）。"""
        if not self.cells:
            return []
        width = max(col for _, col in self.cells)
        return self.row_values(1, width)

    @property
    def columns(self):
        """`export_excel` 的自动列宽要遍历它。"""
        if not self.cells:
            return []
        width = max(col for _, col in self.cells)
        out = []
        for col in range(1, width + 1):
            out.append(tuple(
                cell for (r, c), cell in sorted(self.cells.items()) if c == col
            ))
        return out


def _col_letter(index: int) -> str:
    """1 → A，26 → Z，27 → AA。"""
    letters = ""
    while index > 0:
        index, rem = divmod(index - 1, 26)
        letters = chr(ord("A") + rem) + letters
    return letters


class _RecordingWorkbook:
    """假的 ``openpyxl.Workbook``，把建出来的工作表留在 ``instances`` 里。"""

    instances = []

    def __init__(self):
        self._sheets = [_FakeWorksheet("Sheet")]
        self.saved_to = None
        _RecordingWorkbook.instances.append(self)

    @property
    def active(self):
        return self._sheets[0]

    @property
    def worksheets(self):
        return self._sheets

    def create_sheet(self, title):
        ws = _FakeWorksheet(title)
        self._sheets.append(ws)
        return ws

    def save(self, path):
        self.saved_to = path


@pytest.fixture
def fake_openpyxl(monkeypatch):
    """注入一个记录型假 openpyxl。

    刻意无条件覆盖 —— 真库装没装都跑同一套断言，结果可复现。
    真库在的环境另有一条 `TestRealOpenpyxl` 用真库验表头。
    """
    _RecordingWorkbook.instances = []

    module = types.ModuleType("openpyxl")
    module.Workbook = _RecordingWorkbook

    styles = types.ModuleType("openpyxl.styles")

    class _Style:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    styles.Font = _Style
    styles.PatternFill = _Style
    styles.Alignment = _Style
    module.styles = styles

    monkeypatch.setitem(sys.modules, "openpyxl", module)
    monkeypatch.setitem(sys.modules, "openpyxl.styles", styles)
    return _RecordingWorkbook


class TestExcelColumnAlignment:
    """表头与数据是两处手写的列表，顺序写反会静默错位。"""

    @staticmethod
    def _sheet(tmp_path, reports):
        export_excel(reports, output_path=str(tmp_path / "report.xlsx"))
        return _RecordingWorkbook.instances[-1].active

    def test_header_starts_with_the_legacy_eleven(self, fake_openpyxl, tmp_path):
        ws = self._sheet(tmp_path, [_report()])
        header = ws.header_values()

        assert header[:11] == [
            "板号", "时间", "总分", "判定", "粗糙度均匀性",
            "粗糙度标准差", "方向一致性", "氧化面积%",
            "磨料嵌入数", "未粗化面积%", "预警",
        ]

    def test_legacy_values_are_still_aligned(self, fake_openpyxl, tmp_path):
        ws = self._sheet(tmp_path, [_report()])
        header = ws.header_values()
        row = ws.row_values(2, len(header))
        by_name = dict(zip(header, row))

        assert by_name["板号"] == "B-001"
        assert by_name["总分"] == 82.5
        assert by_name["判定"] == "OK"
        assert by_name["氧化面积%"] == 1.25
        assert by_name["磨料嵌入数"] == 3

    def test_defect_sheet_is_separate_from_the_report_sheet(
        self, fake_openpyxl, tmp_path
    ):
        """缺陷工作表有自己的 9 列，不该被报告表影响。"""
        defect = Defect(type="oxidation", mask=None, area_pixels=100,
                        area_mm2=0.01, centroid=(5, 6), bbox=(1, 2, 3, 4),
                        severity=0.5, confidence=0.8)
        export_excel([_report()], defects_list=[[defect]],
                     output_path=str(tmp_path / "report.xlsx"))
        wb = _RecordingWorkbook.instances[-1]
        detail = wb.worksheets[1]

        assert detail.title == "缺陷详情"
        assert detail.header_values() == [
            "板号", "缺陷类型", "面积(mm²)", "严重度",
            "置信度", "X1", "Y1", "X2", "Y2",
        ]
        assert detail.row_values(2, 9) == ["B-001", "oxidation", 0.01, 0.5,
                                          0.8, 1, 2, 3, 4]

    def test_falls_back_to_csv_when_openpyxl_is_missing(
        self, tmp_path, monkeypatch
    ):
        """没有 openpyxl 时回退 CSV —— 回退路径也得遵守同一列契约。"""
        import builtins

        real_import = builtins.__import__

        def _no_openpyxl(name, *args, **kwargs):
            if name.startswith("openpyxl"):
                raise ImportError("模拟未安装 openpyxl")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _no_openpyxl)
        fallback = tmp_path / "fallback.csv"

        export_excel([_report()], output_path=str(fallback))

        with open(fallback, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        assert tuple(header) == LEGACY_CSV_COLUMNS


class TestRealOpenpyxl:
    """真 openpyxl 在的环境里，用真库再验一次表头。

    假库只保证我们自己那套顺序自洽；真库才能证明 ``openpyxl`` 收到的
    列号与表头一致（假库的 ``cell()`` 语义是自己写的）。
    """

    def test_real_workbook_header_matches(self, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        path = tmp_path / "real.xlsx"

        export_excel([_report()], output_path=str(path))

        wb = openpyxl.load_workbook(str(path))
        ws = wb.active
        header = [c.value for c in ws[1]]
        row = [c.value for c in ws[2]]

        assert header == [
            "板号", "时间", "总分", "判定", "粗糙度均匀性",
            "粗糙度标准差", "方向一致性", "氧化面积%",
            "磨料嵌入数", "未粗化面积%", "预警",
        ]
        by_name = dict(zip(header, row))
        assert by_name["氧化面积%"] == 1.25


# ============================================================================
# JSON / PDF
# ============================================================================

class TestJsonExport:

    def test_defects_are_attached_per_report(self, tmp_path):
        defect = Defect(type="embedding", mask=None, area_pixels=12,
                        area_mm2=0.0012, centroid=(3, 4), bbox=(1, 1, 5, 5),
                        severity=0.1, confidence=0.8)
        path = tmp_path / "report.json"
        export_json([_report()], defects_list=[[defect]], output_path=str(path))

        with open(path, encoding="utf-8") as f:
            entry = json.load(f)[0]

        assert len(entry["defects"]) == 1
        assert entry["defects"][0]["type"] == "embedding"
        assert entry["defects"][0]["bbox"] == [1, 1, 5, 5]


class TestPdfExport:
    """fpdf2 在本环境未安装，只能测"没装时不崩"这一条。"""

    def test_missing_fpdf_returns_quietly(self, tmp_path):
        path = tmp_path / "report.pdf"

        export_pdf(_report(), output_path=str(path))

        # 没有 fpdf2 时只是打印一行警告，不抛异常、不留下半个文件
        assert not path.exists() or path.stat().st_size == 0
