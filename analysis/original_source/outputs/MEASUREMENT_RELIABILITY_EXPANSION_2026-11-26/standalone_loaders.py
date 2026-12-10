"""Self-contained data readers extracted verbatim from audited historical loaders.
Only I/O functions/constants, without historical training dependencies.
"""
from pathlib import Path
import zipfile,hashlib,math,types
from xml.etree import ElementTree as ET
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
WHEAT_DIR=ROOT/'research/wheat_idrc2016_audit_2026-10-21'
WVA=ROOT/'outputs/NCS_EXPERIMENT_SCALING_2026-11-16/WVAPOL_PROTOCOL'
record={'files':{}}
def protect(p):record['files'][str(Path(p).relative_to(ROOT)).replace('\\','/')]=hashlib.sha256(Path(p).read_bytes()).hexdigest()
INSTRUMENTS = {
    "A1": ("ManufacturerA/Cal_ManufacturerA.xlsx", "CalSetA1"),
    "A2": ("ManufacturerA/Cal_ManufacturerA.xlsx", "CalSetA2"),
    "A3": ("ManufacturerA/Cal_ManufacturerA.xlsx", "CalSetA3"),
    "A4": ("ManufacturerA/Test_ManufacturerA.xlsx", "Wheat"),
    "B1": ("ManufacturerB/Cal_ManufacturerB.xlsx", "CalSetB1"),
    "B2": ("ManufacturerB/Cal_ManufacturerB.xlsx", "CalSetB2"),
    "B3": ("ManufacturerB/Cal_ManufacturerB.xlsx", "CalSetB3"),
    "B4": ("ManufacturerB/Test_ManufacturerB.xlsx", "Wheat"),
    "C1": ("ManufacturerC/Test_ManufacturerC.xlsx", "Wheat"),
}

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

def _column_index(reference: str) -> int:
    letters = "".join(character for character in reference if character.isalpha())
    value = 0
    for character in letters:
        value = value * 26 + ord(character.upper()) - ord("A") + 1
    return value - 1

def _xlsx_sheet_rows(path: Path, sheet_name: str):
    with zipfile.ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        selected = next(
            sheet
            for sheet in workbook.findall(".//m:sheets/m:sheet", NS)
            if sheet.attrib.get("name") == sheet_name
        )
        relationship_id = selected.attrib[f"{{{NS['r']}}}id"]
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(
            item.attrib["Target"]
            for item in relationships
            if item.attrib["Id"] == relationship_id
        )
        if target.startswith("/"):
            target = target.lstrip("/")
        elif not target.startswith("xl/"):
            target = "xl/" + target

        shared_strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(node.text or "" for node in item.findall(".//m:t", NS))
                for item in shared_root.findall("m:si", NS)
            ]

        sheet_root = ET.fromstring(archive.read(target))
        rows = {}
        for row in sheet_root.findall(".//m:sheetData/m:row", NS):
            row_index = int(row.attrib["r"])
            values = {}
            for cell in row.findall("m:c", NS):
                column = _column_index(cell.attrib["r"])
                cell_type = cell.attrib.get("t")
                if cell_type == "inlineStr":
                    value = "".join(
                        node.text or "" for node in cell.findall(".//m:t", NS)
                    )
                else:
                    node = cell.find("m:v", NS)
                    value = None if node is None else node.text
                    if cell_type == "s" and value is not None:
                        value = shared_strings[int(value)]
                values[column] = value
            rows[row_index] = values
    return rows

def read_sheet(relative_path: str, sheet: str) -> dict:
    path = WHEAT_DIR / relative_path
    rows = _xlsx_sheet_rows(path, sheet)
    if 1 not in rows:
        raise ValueError(f"{path.name}:{sheet}: no header row")
    max_column = max(rows[1])
    header = [rows[1].get(column) for column in range(max_column + 1)]
    if str(header[0]).strip().lower() != "id":
        raise ValueError(f"{path.name}:{sheet}: first column is not ID")
    has_protein = str(header[1]).strip().lower() == "protein"
    spectral_start = 2 if has_protein else 1
    axes = np.asarray([float(value) for value in header[spectral_start:]], float)
    ids, protein, spectra = [], [], []
    for row_index in sorted(rows):
        if row_index == 1:
            continue
        row = [rows[row_index].get(column) for column in range(max_column + 1)]
        if row[0] is None:
            continue
        ids.append(str(row[0]).strip())
        if has_protein:
            protein.append(float(row[1]))
        spectra.append(np.asarray(row[spectral_start:], dtype=float))
    return {
        "ids": ids,
        "protein": np.asarray(protein, float) if has_protein else None,
        "axes": axes,
        "spectra": np.vstack(spectra),
        "has_protein": has_protein,
    }

def parse_number(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    if text in {"", "NA", "NaN", "nan", "null", "None"}:
        return None
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        value_float = float(text)
    except ValueError:
        return None
    return value_float if math.isfinite(value_float) else None

def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", dtype=str)

def read_spectra(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    frame = pd.read_csv(path, sep=";", dtype=str)
    feature_columns = [
        column for column in frame.columns if column.startswith("NIRS.")
    ]
    axis = np.asarray(
        [float(column[5:]) for column in feature_columns],
        float,
    )
    ids = frame["Leaf_ID"].astype(str).str.strip().tolist()
    matrix = np.asarray(
        [
            [parse_number(value) for value in row]
            for row in frame[feature_columns].itertuples(index=False, name=None)
        ],
        float,
    )
    if not np.isfinite(matrix).all():
        raise AssertionError(f"non-finite spectra in {path.name}")
    return matrix, axis, ids

def load_wva():
 data=WVA.parent/'DATA/WVAPOL'
 traits=wva.read_table(data/'01_Phenotyping_traits.csv');design=wva.read_table(data/'02_Design_Greenhouse_experiment.csv')
 for f in [traits,design]:f['Leaf_ID']=f.Leaf_ID.astype(str).str.strip()
 design['IDVar']=design.IDVar.astype(str).str.strip()
 dm=design[design.IDVar!=''].drop_duplicates('Leaf_ID',keep='first').set_index('Leaf_ID').to_dict('index')
 tv={t:{r.Leaf_ID:wva.parse_number(r[t]) for _,r in traits.iterrows()} for t in ['LMA','WQ']}
 xr,ar,ir=wva.read_spectra(data/'12_Raw_MicroNIR_spectra.csv');xt,at,it=wva.read_spectra(data/'13_Raw_NeoSpectra_spectra.csv')
 ri={v:i for i,v in enumerate(ir)};ti={v:i for i,v in enumerate(it)}
 ids=[i for i in sorted(set(ir)&set(it)) if i in dm and dm[i]['IDVar'] and all(tv[t].get(i) is not None for t in tv)]
 grid=ar[(ar>=1350)&(ar<=1676)];a=np.vstack([np.interp(grid,ar,xr[ri[i]]) for i in ids]);b=np.vstack([np.interp(grid,at,xt[ti[i]]) for i in ids])
 for fn in ['01_Phenotyping_traits.csv','02_Design_Greenhouse_experiment.csv','12_Raw_MicroNIR_spectra.csv','13_Raw_NeoSpectra_spectra.csv']:protect(data/fn)
 return a,b,{t:np.asarray([tv[t][i] for i in ids])[:,None] for t in tv},np.asarray(ids),np.asarray([dm[i]['IDVar'] for i in ids])
wva=types.SimpleNamespace(read_table=read_table,parse_number=parse_number,read_spectra=read_spectra)
