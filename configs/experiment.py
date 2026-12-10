"""Input paths and field definitions for workbook-based data preparation."""
from pathlib import Path

OUTPUT_ROOT = Path("./outputs")

# -----------------------------------------------------------------------------
# Data paths
# -----------------------------------------------------------------------------
EXCEL_PATH = Path("/path/to/RPL亚组文本与编号_AL_0715.xlsx")
IMAGE_ROOT = Path("/path/to/all_images")

# The workbook may contain one blank row above the header. ``None`` enables
# automatic header-row detection by looking for ID_COLUMN.
EXCEL_HEADER_ROW = None

# -----------------------------------------------------------------------------
# Excel columns
# -----------------------------------------------------------------------------
ID_COLUMN = "img_num"
TEXT_COLUMN = "文本报告"
DIAGNOSIS_COLUMN = "诊断"
LABEL_COLUMN = "是否为脾肾两虚证"
PREGNANCY_COLUMN = "是否妊娠"

LABEL_MAPPING = {"否": 0, "是": 1}
PREGNANCY_MAPPING = {"否": 0, "是": 1}

# All SFY and Z images may be placed in one folder. Recursive scanning is
# supported. Each ID must match exactly one image.
IMAGE_ID_REGEX = r"^(SFY\d+|Z\d+)"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
RECURSIVE_IMAGE_SCAN = True
