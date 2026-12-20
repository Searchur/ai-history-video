"""Offline bundled font loader for Cairo (Windows DirectWrite / macOS CoreText / Linux Fontconfig).

Loads local TTF/OTF assets from `assets/fonts/` directly into the current process with zero
network downloads and zero OS font installation required, plus automatic cross-font glyph fallback
(e.g. `ő` in Erdős or `≠` in Latin titles) using cached TrueType cmap tables.
"""

from __future__ import annotations

import ctypes
import importlib.util
import struct
import sys
from functools import lru_cache
from pathlib import Path

import cairo

from .config import FONTS_DIR, LATIN, MATH_FONT, SERIF

# Bundled font files (all SIL OFL 1.1) inside assets/fonts/
FONT_FILES = {
    (SERIF, False): ("NotoSerifSC-VF.ttf", 400.0),
    (SERIF, True): ("NotoSerifSC-VF.ttf", 700.0),
    (LATIN, False): ("STIXTwoText-Regular.ttf", None),
    (LATIN, True): ("STIXTwoText-Bold.ttf", None),
    (MATH_FONT, False): ("STIXTwoMath-Regular.ttf", None),
    (MATH_FONT, True): ("STIXTwoMath-Regular.ttf", None),
}

REQUIRED_FONT_FILES = (
    "NotoSerifSC-VF.ttf",
    "STIXTwoText-Regular.ttf",
    "STIXTwoText-Bold.ttf",
    "STIXTwoMath-Regular.ttf",
)

# Fallback chain when a glyph is not present in the requested font's cmap
_FALLBACK_ORDER = {
    SERIF: (SERIF, LATIN, MATH_FONT),
    LATIN: (LATIN, MATH_FONT, SERIF),
    MATH_FONT: (MATH_FONT, LATIN, SERIF),
}

_KEEP_ALIVE: list = []
_REGISTERED_POSIX = False


@lru_cache(maxsize=16)
def _read_cmap(ttf_path: Path) -> frozenset[int]:
    """Parse TrueType/OpenType `cmap` table (formats 4 & 12) to inspect supported Unicode codepoints."""
    if not ttf_path.exists():
        return frozenset()
    data = ttf_path.read_bytes()
    if len(data) < 12:
        return frozenset()
    num_tables = struct.unpack_from(">H", data, 4)[0]
    cmap_off = None
    for i in range(num_tables):
        tag, _, off, _ = struct.unpack_from(">4sIII", data, 12 + i * 16)
        if tag == b"cmap":
            cmap_off = off
            break
    if cmap_off is None:
        return frozenset()
    _, num_sub = struct.unpack_from(">HH", data, cmap_off)
    cps: set[int] = set()
    for i in range(num_sub):
        _, _, sub_off = struct.unpack_from(">HHI", data, cmap_off + 4 + i * 8)
        so = cmap_off + sub_off
        if so + 2 > len(data):
            continue
        fmt = struct.unpack_from(">H", data, so)[0]
        if fmt == 4:
            seg2 = struct.unpack_from(">H", data, so + 6)[0]
            seg = seg2 // 2
            end_codes = struct.unpack_from(f">{seg}H", data, so + 14)
            start_codes = struct.unpack_from(f">{seg}H", data, so + 16 + seg2)
            for s, e in zip(start_codes, end_codes):
                if s != 0xFFFF:
                    cps.update(range(s, e + 1))
        elif fmt == 12:
            ng = struct.unpack_from(">I", data, so + 12)[0]
            for g in range(ng):
                s, e, _ = struct.unpack_from(">III", data, so + 16 + g * 12)
                cps.update(range(s, e + 1))
    return frozenset(cps)


def _cmap_for_family(family: str) -> frozenset[int]:
    entry = FONT_FILES.get((family, False))
    if not entry:
        return frozenset()
    return _read_cmap(FONTS_DIR / entry[0])


# ---------------------------------------------------------------------------
# Windows DirectWrite -> Cairo native FontFace loader
# ---------------------------------------------------------------------------

def _win32_com_method(obj_ptr: ctypes.c_void_p, vtbl_index: int, restype, *argtypes):
    vtbl = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[vtbl_index])
    return lambda *args: fn(obj_ptr, *args)


@lru_cache(maxsize=1)
def _win32_dwrite_bridge():
    """Initialize DirectWrite + Pycairo CAPI bridge once per process."""
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class DWRITE_FONT_AXIS_VALUE(ctypes.Structure):
        _fields_ = [("axisTag", ctypes.c_uint32), ("value", ctypes.c_float)]

    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    capi_ptr = ctypes.pythonapi.PyCapsule_GetPointer(cairo.CAPI, b"cairo.CAPI")
    fn_ptr = ctypes.cast(capi_ptr, ctypes.POINTER(ctypes.c_void_p))[4]
    font_face_from_ptr = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p)(fn_ptr)

    spec = importlib.util.find_spec("cairo._cairo")
    if not spec or not spec.origin:
        return None
    pyd = ctypes.CDLL(spec.origin)
    if not hasattr(pyd, "cairo_dwrite_font_face_create_for_dwrite_fontface"):
        return None
    pyd.cairo_dwrite_font_face_create_for_dwrite_fontface.argtypes = [ctypes.c_void_p]
    pyd.cairo_dwrite_font_face_create_for_dwrite_fontface.restype = ctypes.c_void_p

    dwrite = ctypes.WinDLL("dwrite")
    dwrite.DWriteCreateFactory.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(GUID),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    dwrite.DWriteCreateFactory.restype = ctypes.c_long

    # Try IDWriteFactory6 first (Windows 10 1809+ / Windows 11: supports variable font axes)
    iid_f6 = GUID(0xF3744D80, 0x21F7, 0x42EB, (ctypes.c_ubyte * 8)(0xB3, 0x5D, 0x99, 0x5B, 0xC7, 0x2F, 0xC2, 0x23))
    iid_f0 = GUID(0xB859EE5A, 0xD838, 0x4B5B, (ctypes.c_ubyte * 8)(0xA2, 0xE8, 0x1A, 0xDC, 0x7D, 0x93, 0xDB, 0x48))

    factory = ctypes.c_void_p()
    has_f6 = dwrite.DWriteCreateFactory(0, ctypes.byref(iid_f6), ctypes.byref(factory)) == 0
    if not has_f6:
        if dwrite.DWriteCreateFactory(0, ctypes.byref(iid_f0), ctypes.byref(factory)) != 0:
            return None

    _KEEP_ALIVE.append(factory)

    # IDWriteFactory vtable: [7]=CreateFontFileReference, [9]=CreateFontFace
    create_file_ref = _win32_com_method(
        factory, 7, ctypes.c_long, wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )
    create_font_face = _win32_com_method(
        factory,
        9,
        ctypes.c_long,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    )
    # IDWriteFactory6 vtable: [48]=CreateFontFaceReference(file, faceIdx, sims, axisValues, axisCount, out)
    create_ffref6 = (
        _win32_com_method(
            factory,
            48,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(DWRITE_FONT_AXIS_VALUE),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        )
        if has_f6
        else None
    )

    return (
        pyd.cairo_dwrite_font_face_create_for_dwrite_fontface,
        font_face_from_ptr,
        create_file_ref,
        create_font_face,
        create_ffref6,
        DWRITE_FONT_AXIS_VALUE,
    )


@lru_cache(maxsize=32)
def _win32_load_face(filename: str, weight: float | None) -> cairo.FontFace | None:
    path = (FONTS_DIR / filename).resolve()
    if not path.exists():
        return None
    bridge = _win32_dwrite_bridge()
    if bridge is None:
        return None
    create_cairo_dw, wrap_face, create_file_ref, create_font_face, create_ffref6, axis_cls = bridge

    ffile = ctypes.c_void_p()
    if create_file_ref(str(path), None, ctypes.byref(ffile)) != 0:
        return None

    fface = ctypes.c_void_p()
    if weight is not None and create_ffref6 is not None:
        wght_tag = int.from_bytes(b"wght", "little")
        axis = axis_cls(wght_tag, float(weight))
        ffref = ctypes.c_void_p()
        if create_ffref6(ffile, 0, 0, ctypes.byref(axis), 1, ctypes.byref(ffref)) != 0:
            return None
        create_ff3 = _win32_com_method(ffref, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))
        if create_ff3(ctypes.byref(fface)) != 0:
            return None
        _KEEP_ALIVE.extend((ffile, ffref, fface))
    else:
        # DWRITE_FONT_FACE_TYPE_TRUETYPE = 1, OTF/CFF = 2
        ftype = 2 if path.suffix.lower() == ".otf" else 1
        sim = 1 if (weight is not None and weight >= 600.0) else 0
        if create_font_face(ftype, 1, ctypes.byref(ffile), 0, sim, ctypes.byref(fface)) != 0:
            return None
        _KEEP_ALIVE.extend((ffile, fface))

    cptr = create_cairo_dw(fface)
    if not cptr:
        return None
    face = wrap_face(cptr)
    _KEEP_ALIVE.append(face)
    return face


# ---------------------------------------------------------------------------
# macOS CoreText / Linux Fontconfig process-scoped font registration
# ---------------------------------------------------------------------------

def _register_posix_fonts() -> None:
    global _REGISTERED_POSIX
    if _REGISTERED_POSIX or not FONTS_DIR.exists():
        return
    _REGISTERED_POSIX = True
    try:
        if sys.platform == "darwin":
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            ct = ctypes.CDLL("/System/Library/Frameworks/CoreText.framework/CoreText")
            cf.CFURLCreateFromFileSystemRepresentation.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_bool,
            ]
            cf.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            ct.CTFontManagerRegisterFontsForURL.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
            ct.CTFontManagerRegisterFontsForURL.restype = ctypes.c_bool
            for p in sorted(FONTS_DIR.glob("*.[to]tf")):
                b = str(p.resolve()).encode("utf-8")
                url = cf.CFURLCreateFromFileSystemRepresentation(None, b, len(b), False)
                if url:
                    ct.CTFontManagerRegisterFontsForURL(url, 1, None)  # kCTFontManagerScopeProcess = 1
                    cf.CFRelease(url)
        elif sys.platform.startswith("linux"):
            fc = ctypes.CDLL("libfontconfig.so.1")
            fc.FcConfigAppFontAddDir.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            fc.FcConfigAppFontAddDir.restype = ctypes.c_int
            fc.FcConfigAppFontAddDir(None, str(FONTS_DIR.resolve()).encode("utf-8"))
    except Exception:
        pass


def ensure_fonts_loaded() -> None:
    """Eagerly verify/register bundled fonts for the current process."""
    if sys.platform == "win32":
        for (fam, bold), (fname, wght) in FONT_FILES.items():
            _win32_load_face(fname, wght)
    else:
        _register_posix_fonts()


def set_font(ctx: cairo.Context, family: str = SERIF, bold: bool = False, size: float | None = None) -> None:
    """Select a bundled offline font on `ctx`, falling back gracefully to system fonts if absent."""
    if sys.platform == "win32":
        entry = FONT_FILES.get((family, bool(bold)))
        if entry is not None:
            face = _win32_load_face(entry[0], entry[1])
            if face is not None:
                ctx.set_font_face(face)
                if size is not None:
                    ctx.set_font_size(size)
                return
    else:
        _register_posix_fonts()

    ctx.select_font_face(
        family,
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    if size is not None:
        ctx.set_font_size(size)


def _split_runs(s: str, family: str) -> list[tuple[str, str]]:
    """Fast-path single run if all characters exist in primary cmap; otherwise split by fallback font."""
    primary_cp = _cmap_for_family(family)
    if not primary_cp:
        return [(family, s)]

    needs_fb = False
    for ch in s:
        cp = ord(ch)
        if cp >= 0x20 and cp not in primary_cp:
            needs_fb = True
            break
    if not needs_fb:
        return [(family, s)]

    order = _FALLBACK_ORDER.get(family, (family, LATIN, MATH_FONT, SERIF))
    cmaps = [(fam, _cmap_for_family(fam)) for fam in order]
    runs: list[tuple[str, str]] = []
    cur_fam = family
    buf: list[str] = []
    for ch in s:
        cp = ord(ch)
        chosen = family
        if cp >= 0x20 and cp not in primary_cp:
            for fam, cm in cmaps:
                if cp in cm:
                    chosen = fam
                    break
        if chosen != cur_fam and buf:
            runs.append((cur_fam, "".join(buf)))
            buf = [ch]
            cur_fam = chosen
        else:
            buf.append(ch)
            cur_fam = chosen
    if buf:
        runs.append((cur_fam, "".join(buf)))
    return runs


def measure_advance(ctx: cairo.Context, s: str, family: str, size: float, bold: bool = False) -> float:
    """Measure horizontal advance of `s`, matching per-run fallback fonts."""
    runs = _split_runs(s, family)
    if len(runs) == 1:
        set_font(ctx, runs[0][0], bold=bold, size=size)
        return float(ctx.text_extents(s).x_advance)
    adv = 0.0
    for fam, seg in runs:
        set_font(ctx, fam, bold=bold, size=size)
        adv += float(ctx.text_extents(seg).x_advance)
    return adv


def draw_text_runs(ctx: cairo.Context, s: str, family: str, size: float, bold: bool = False) -> float:
    """Draw `s` starting at the current point with automatic glyph fallback; returns x_advance."""
    runs = _split_runs(s, family)
    if len(runs) == 1:
        set_font(ctx, runs[0][0], bold=bold, size=size)
        ext = ctx.text_extents(s)
        ctx.show_text(s)
        return float(ext.x_advance)
    total = 0.0
    for fam, seg in runs:
        set_font(ctx, fam, bold=bold, size=size)
        ext = ctx.text_extents(seg)
        ctx.show_text(seg)
        total += float(ext.x_advance)
    return total
