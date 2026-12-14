from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union
from xml.parsers import expat


SVG_NAMESPACE = "http://www.w3.org/2000/svg"
XLINK_NAMESPACE = "http://www.w3.org/1999/xlink"
XML_NAMESPACE = "http://www.w3.org/XML/1998/namespace"

MAX_SVG_BYTES = 2 * 1024 * 1024
MAX_SVG_ELEMENTS = 50_000
MAX_SVG_DEPTH = 64
MAX_SVG_DIMENSION = 1_000_000
MAX_SVG_EXPANDED_ELEMENTS = 200_000
MAX_SVG_STYLE_RULES = 2_000
MAX_SVG_STYLE_APPLICATIONS = 1_000_000
MAX_SVG_FILTER_RADIUS = 1_000
MAX_SVG_REGION_PERCENT = 1_000
MAX_SVG_BOUNDING_BOX_FACTOR = 10

_NAMESPACE_SEPARATOR = "\x1f"


class InvalidSvgError(ValueError):
    pass


@dataclass(frozen=True)
class SvgInfo:
    width: Optional[float]
    height: Optional[float]
    view_box: Optional[Tuple[float, float, float, float]]


@dataclass
class SanitizeReport:
    removed_elements: int = 0
    removed_attributes: int = 0
    removed_declarations: int = 0
    removed_style_rules: int = 0
    inlined_style_rules: int = 0

    @property
    def removed(self) -> int:
        return (
            self.removed_elements + self.removed_attributes
            + self.removed_declarations + self.removed_style_rules
        )


@dataclass(frozen=True)
class VectorFormat:
    extension: str
    mime_type: str
    sanitize: Callable[[str], str]
    probe: Callable[[str], SvgInfo]
    sanitize_with_report: Callable[[str], Tuple[str, "SanitizeReport"]]


class VectorFormatRegistry:
    def __init__(self) -> None:
        self._by_extension: Dict[str, VectorFormat] = {}

    def register(self, fmt: VectorFormat) -> None:
        self._by_extension[fmt.extension.lower()] = fmt

    def get(self, extension: str) -> Optional[VectorFormat]:
        return self._by_extension.get(_dotted(extension))

    def is_registered(self, extension: str) -> bool:
        return _dotted(extension) in self._by_extension


def _dotted(extension: str) -> str:
    lowered = extension.lower()
    return lowered if lowered.startswith(".") else f".{lowered}"


vector_format_registry = VectorFormatRegistry()


_TEXT_ELEMENTS = frozenset({"text", "tspan", "textPath", "title", "desc"})

_FILTER_PRIMITIVES = frozenset({
    "feBlend", "feColorMatrix", "feComponentTransfer", "feComposite", "feDropShadow",
    "feFlood", "feFuncA", "feFuncB", "feFuncG", "feFuncR", "feGaussianBlur",
    "feMerge", "feMergeNode", "feMorphology", "feOffset",
})

ALLOWED_ELEMENTS = frozenset({
    "svg", "g", "defs", "symbol", "use", "title", "desc",
    "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
    "text", "tspan", "textPath",
    "linearGradient", "radialGradient", "stop",
    "clipPath", "mask", "pattern", "marker", "filter",
}) | _FILTER_PRIMITIVES

PRESENTATION_ATTRIBUTES = frozenset({
    "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-opacity",
    "stroke-linecap", "stroke-linejoin", "stroke-miterlimit", "stroke-dasharray",
    "stroke-dashoffset", "opacity", "stop-color", "stop-opacity", "clip-path", "clip-rule",
    "mask", "filter", "marker-start", "marker-mid", "marker-end", "color", "display",
    "visibility", "overflow", "font-family", "font-size", "font-weight", "font-style",
    "font-variant", "font-stretch", "text-anchor", "dominant-baseline", "alignment-baseline",
    "baseline-shift", "letter-spacing", "word-spacing", "text-decoration", "writing-mode",
    "direction", "unicode-bidi", "paint-order", "vector-effect", "shape-rendering",
    "text-rendering", "image-rendering", "color-interpolation", "color-interpolation-filters",
    "flood-color", "flood-opacity", "lighting-color", "mix-blend-mode", "isolation",
    "transform-origin",
})

_STYLE_ONLY_PROPERTIES = frozenset({"font"})

ALLOWED_ATTRIBUTES = PRESENTATION_ATTRIBUTES | frozenset({
    "id", "class", "style", "transform", "viewBox", "preserveAspectRatio", "version",
    "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "rx", "ry", "fx", "fy", "fr",
    "width", "height", "d", "points", "pathLength",
    "dx", "dy", "rotate", "textLength", "lengthAdjust", "startOffset", "method", "spacing", "side",
    "gradientUnits", "gradientTransform", "spreadMethod", "offset",
    "patternUnits", "patternContentUnits", "patternTransform",
    "clipPathUnits", "maskUnits", "maskContentUnits",
    "refX", "refY", "markerWidth", "markerHeight", "markerUnits", "orient",
    "filterUnits", "primitiveUnits", "in", "in2", "result", "stdDeviation", "mode",
    "operator", "k1", "k2", "k3", "k4", "values", "type", "radius",
    "tableValues", "slope", "intercept", "amplitude", "exponent",
    "href",
})

_HREF_KEYS = frozenset({"href", f"{XLINK_NAMESPACE}{_NAMESPACE_SEPARATOR}href"})
_XML_SPACE_KEY = f"{XML_NAMESPACE}{_NAMESPACE_SEPARATOR}space"

_LOCAL_REFERENCE = re.compile(r"#[A-Za-z_][\w.\-:]*")
_LOCAL_URL = re.compile(r"""url\(\s*(['"]?)#[A-Za-z_][\w.\-:]*\1\s*\)""", re.IGNORECASE)
_FUNCTION_CALL = re.compile(r"(?<![\w-])([\w-]+)\s*\(")
_ALLOWED_FUNCTIONS = frozenset({
    "url", "rgb", "rgba", "hsl", "hsla", "hwb", "lab", "lch", "oklab", "oklch", "color",
    "matrix", "translate", "translatex", "translatey", "scale", "scalex", "scaley",
    "rotate", "skewx", "skewy", "calc",
})
_FORBIDDEN_VALUE_FRAGMENTS = ("\\", "/*", "<", "@", "expression")
_URL_CALL = re.compile(r"url\s*\(", re.IGNORECASE)
_NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_NUMBER_WITH_UNIT = re.compile(rf"\s*({_NUMBER})\s*(?:px)?\s*", re.ASCII)
_PLAIN_NUMBER = re.compile(_NUMBER, re.ASCII)


@dataclass
class _Element:
    name: str
    attributes: Dict[str, str]
    children: List[Union["_Element", str]] = field(default_factory=list)


class _StopParsing(Exception):
    pass


def _value_is_safe(value: str) -> bool:
    lowered = value.lower()
    if any(fragment in lowered for fragment in _FORBIDDEN_VALUE_FRAGMENTS):
        return False
    if any(ord(char) < 0x20 and char not in "\t\n\r" for char in value):
        return False
    for match in _FUNCTION_CALL.finditer(value):
        if match.group(1).lower() not in _ALLOWED_FUNCTIONS:
            return False
    remainder = _LOCAL_URL.sub("", value)
    return _URL_CALL.search(remainder) is None


def _style_declarations(value: str, report: Optional[SanitizeReport] = None) -> List[Tuple[str, str]]:
    kept: List[Tuple[str, str]] = []
    for declaration in value.split(";"):
        if not declaration.strip():
            continue
        if ":" not in declaration:
            if report is not None:
                report.removed_declarations += 1
            continue
        prop, prop_value = declaration.split(":", 1)
        prop = prop.strip().lower()
        prop_value = prop_value.strip()
        allowed = prop in PRESENTATION_ATTRIBUTES or prop in _STYLE_ONLY_PROPERTIES
        if allowed and prop_value and _value_is_safe(prop_value):
            kept.append((prop, prop_value))
        elif report is not None:
            report.removed_declarations += 1
    return kept


def _join_declarations(declarations: List[Tuple[str, str]]) -> str:
    return ";".join(f"{prop}:{prop_value}" for prop, prop_value in declarations)


def _sanitize_style(value: str, report: Optional[SanitizeReport] = None) -> str:
    return _join_declarations(_style_declarations(value, report))


_SIMPLE_SELECTOR = re.compile(r"([A-Za-z][\w-]*)?(?:([.#])([A-Za-z_][\w-]*))?")
_CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


@dataclass(frozen=True)
class _StyleRule:
    element: Optional[str]
    kind: Optional[str]
    name: Optional[str]
    specificity: Tuple[int, int, int]
    order: int
    declarations: Tuple[Tuple[str, str], ...]


def _skip_block(text: str, start: int) -> int:
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth <= 0:
                return index + 1
        elif char == ";" and depth == 0:
            return index + 1
        index += 1
    return len(text)


def _parse_stylesheet(text: str, report: SanitizeReport) -> List[_StyleRule]:
    text = _CSS_COMMENT.sub(" ", text)
    rules: List[_StyleRule] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        if text[index] == "@":
            index = _skip_block(text, index)
            report.removed_style_rules += 1
            continue
        open_brace = text.find("{", index)
        if open_brace < 0:
            report.removed_style_rules += 1
            break
        close_brace = text.find("}", open_brace)
        nested = text.find("{", open_brace + 1)
        if close_brace < 0 or (0 <= nested < close_brace):
            index = _skip_block(text, open_brace)
            report.removed_style_rules += 1
            continue
        selectors = text[index:open_brace]
        body = text[open_brace + 1:close_brace]
        index = close_brace + 1
        collapsed: Dict[str, str] = {}
        for prop, prop_value in _style_declarations(body, report):
            collapsed.pop(prop, None)
            collapsed[prop] = prop_value
        declarations = tuple(collapsed.items())
        for selector in selectors.split(","):
            selector = selector.strip()
            match = _SIMPLE_SELECTOR.fullmatch(selector)
            if not selector or not match or not declarations:
                report.removed_style_rules += 1
                continue
            if len(rules) >= MAX_SVG_STYLE_RULES:
                raise InvalidSvgError(f"SVG stylesheet has more than {MAX_SVG_STYLE_RULES} rules")
            element, kind, name = match.groups()
            specificity = (int(kind == "#"), int(kind == "."), int(element is not None))
            rules.append(_StyleRule(element, kind, name, specificity, len(rules), declarations))
    return rules


def _inline_stylesheet(root: "_Element", rules: List[_StyleRule], report: SanitizeReport) -> None:
    if not rules:
        return
    by_key: Dict[Tuple[Optional[str], str], List[_StyleRule]] = {}
    for rule in rules:
        if rule.kind == "#":
            key = ("#", rule.name)
        elif rule.kind == ".":
            key = (".", rule.name)
        else:
            key = ("", rule.element)
        by_key.setdefault(key, []).append(rule)
    used = set()
    applied = 0
    inlined_bytes = 0
    pending = [root]
    while pending:
        element = pending.pop()
        pending.extend(child for child in element.children if isinstance(child, _Element))
        candidates = list(by_key.get(("", element.name), ()))
        element_id = element.attributes.get("id")
        if element_id:
            candidates.extend(by_key.get(("#", element_id), ()))
        for class_name in element.attributes.get("class", "").split():
            candidates.extend(by_key.get((".", class_name), ()))
        matched = [
            rule for rule in candidates
            if rule.element is None or rule.element == element.name
        ]
        if not matched:
            continue
        applied += len(matched)
        if applied > MAX_SVG_STYLE_APPLICATIONS:
            raise InvalidSvgError("SVG stylesheet matches too many elements")
        merged: Dict[str, str] = {}
        for rule in sorted(matched, key=lambda item: (item.specificity, item.order)):
            used.add(rule.order)
            for prop, prop_value in rule.declarations:
                merged.pop(prop, None)
                merged[prop] = prop_value
        for prop, prop_value in _style_declarations(element.attributes.get("style", "")):
            merged.pop(prop, None)
            merged[prop] = prop_value
        inlined_bytes += sum(len(prop) + len(prop_value) + 2 for prop, prop_value in merged.items())
        if inlined_bytes > MAX_SVG_BYTES:
            raise InvalidSvgError(f"SVG grows past {MAX_SVG_BYTES} bytes once styles are inlined")
        element.attributes["style"] = _join_declarations(list(merged.items()))
    report.inlined_style_rules += len(used)


def _bounded_number(value: str, limit: float) -> bool:
    numbers = _PLAIN_NUMBER.findall(value)
    return all(abs(float(number)) <= limit for number in numbers)


_REGION_UNITS = {"filter": "filterUnits", "pattern": "patternUnits", "mask": "maskUnits"}
_REGION_ATTRIBUTES = ("x", "y", "width", "height")


def _bound_region(element: "_Element", report: SanitizeReport) -> None:
    if element.name in ("feGaussianBlur", "feDropShadow") and "stdDeviation" in element.attributes:
        if not _bounded_number(element.attributes["stdDeviation"], MAX_SVG_FILTER_RADIUS):
            del element.attributes["stdDeviation"]
            report.removed_attributes += 1
    if element.name == "feMorphology" and "radius" in element.attributes:
        if not _bounded_number(element.attributes["radius"], MAX_SVG_FILTER_RADIUS):
            del element.attributes["radius"]
            report.removed_attributes += 1
    units_key = _REGION_UNITS.get(element.name)
    if units_key is None:
        return
    user_space = element.attributes.get(units_key, "").strip() == "userSpaceOnUse"
    for key in _REGION_ATTRIBUTES:
        value = element.attributes.get(key)
        if value is None:
            continue
        stripped = value.strip()
        if stripped.endswith("%"):
            limit = MAX_SVG_REGION_PERCENT
        else:
            limit = MAX_SVG_DIMENSION if user_space else MAX_SVG_BOUNDING_BOX_FACTOR
        if not _bounded_number(stripped, limit):
            del element.attributes[key]
            report.removed_attributes += 1


_URL_REFERENCE = re.compile(r"""url\(\s*['"]?#([A-Za-z_][\w.\-:]*)""", re.IGNORECASE)
_RENDERED_REFERENCE_TARGETS = frozenset({"pattern", "marker", "mask", "clipPath"})


def _check_expansion(root: "_Element") -> None:
    ids: Dict[str, _Element] = {}
    pending = [root]
    while pending:
        element = pending.pop()
        element_id = element.attributes.get("id")
        if element_id:
            ids[element_id] = element
        pending.extend(child for child in element.children if isinstance(child, _Element))

    def dependencies(element: _Element) -> List[_Element]:
        found = [child for child in element.children if isinstance(child, _Element)]
        if element.name in ("use", "pattern"):
            reference = element.attributes.get("href") or element.attributes.get("xlink:href")
            target = ids.get(reference[1:]) if reference else None
            if target is not None:
                found.append(target)
        for key, value in element.attributes.items():
            if key in _HREF_KEYS or key == "xlink:href" or "url(" not in value.lower():
                continue
            for name in _URL_REFERENCE.findall(value):
                target = ids.get(name)
                if target is not None and target.name in _RENDERED_REFERENCE_TARGETS:
                    found.append(target)
        return found

    limit = MAX_SVG_EXPANDED_ELEMENTS
    sizes: Dict[int, int] = {}
    visiting = set()
    stack = [root]
    while stack:
        element = stack[-1]
        key = id(element)
        if key in sizes:
            stack.pop()
            continue
        if key not in visiting:
            visiting.add(key)
            for dependency in dependencies(element):
                dependency_key = id(dependency)
                if dependency_key in sizes:
                    continue
                if dependency_key in visiting:
                    raise InvalidSvgError("SVG references form a cycle")
                stack.append(dependency)
            continue
        total = 1 + sum(sizes[id(dependency)] for dependency in dependencies(element))
        if total > limit:
            raise InvalidSvgError(f"SVG expands to more than {limit} elements through references")
        sizes[key] = total
        visiting.discard(key)
        stack.pop()


def _sanitize_attribute(
    key: str, value: str, report: Optional[SanitizeReport] = None
) -> Optional[Tuple[str, str]]:
    if key in _HREF_KEYS:
        stripped = value.strip()
        if _LOCAL_REFERENCE.fullmatch(stripped):
            return ("xlink:href" if key != "href" else "href"), stripped
        return None
    if key == _XML_SPACE_KEY:
        return ("xml:space", value) if value in ("default", "preserve") else None
    if key not in ALLOWED_ATTRIBUTES:
        return None
    if key == "style":
        cleaned = _sanitize_style(value, report)
        return ("style", cleaned) if cleaned else None
    if not _value_is_safe(value):
        return None
    return key, value


def _svg_local_name(qualified: str) -> Optional[str]:
    namespace, _, local = qualified.rpartition(_NAMESPACE_SEPARATOR)
    if namespace not in ("", SVG_NAMESPACE):
        return None
    return local


def _refuse_doctype(*_args) -> None:
    raise InvalidSvgError("SVG must not declare a DOCTYPE")


def _refuse_entity(*_args) -> None:
    raise InvalidSvgError("SVG must not declare entities")


def _new_parser() -> expat.XMLParserType:
    parser = expat.ParserCreate(namespace_separator=_NAMESPACE_SEPARATOR)
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartDoctypeDeclHandler = _refuse_doctype
    parser.EntityDeclHandler = _refuse_entity
    parser.UnparsedEntityDeclHandler = _refuse_entity
    parser.ExternalEntityRefHandler = _refuse_entity
    parser.buffer_text = True
    return parser


def _check_size(text: str) -> None:
    if not isinstance(text, str):
        raise InvalidSvgError("SVG must be text")
    if len(text) > MAX_SVG_BYTES:
        raise InvalidSvgError(f"SVG exceeds {MAX_SVG_BYTES} bytes")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError as e:
        raise InvalidSvgError("SVG is not valid Unicode text") from e
    if size > MAX_SVG_BYTES:
        raise InvalidSvgError(f"SVG exceeds {MAX_SVG_BYTES} bytes")


def _parse(text: str, report: SanitizeReport) -> _Element:
    _check_size(text)
    parser = _new_parser()
    stack: List[Optional[_Element]] = []
    root: List[_Element] = []
    stylesheets: List[_Element] = []
    seen_ids = set()
    count = 0

    def start(name: str, attributes: Dict[str, str]) -> None:
        nonlocal count
        count += 1
        if count > MAX_SVG_ELEMENTS:
            raise InvalidSvgError(f"SVG has more than {MAX_SVG_ELEMENTS} elements")
        if len(stack) >= MAX_SVG_DEPTH:
            raise InvalidSvgError(f"SVG nests deeper than {MAX_SVG_DEPTH} levels")
        local = _svg_local_name(name)
        if not stack:
            if local != "svg":
                raise InvalidSvgError("SVG root element must be <svg> in the SVG namespace")
        elif stack[-1] is None or stack[-1].name == "style":
            stack.append(None)
            return
        elif local == "style":
            sheet = _Element("style", {})
            stylesheets.append(sheet)
            stack.append(sheet)
            return
        elif local not in ALLOWED_ELEMENTS:
            report.removed_elements += 1
            stack.append(None)
            return
        kept: Dict[str, str] = {}
        for key, value in attributes.items():
            cleaned = _sanitize_attribute(key, value, report)
            if cleaned is not None:
                kept[cleaned[0]] = cleaned[1]
            elif key != "style":
                report.removed_attributes += 1
        element_id = kept.get("id")
        if element_id is not None:
            if element_id in seen_ids:
                del kept["id"]
                report.removed_attributes += 1
            else:
                seen_ids.add(element_id)
        element = _Element(local, kept)
        _bound_region(element, report)
        if stack:
            stack[-1].children.append(element)
        else:
            root.append(element)
        stack.append(element)

    def end(_name: str) -> None:
        stack.pop()

    def characters(data: str) -> None:
        if not stack or stack[-1] is None:
            return
        if stack[-1].name in _TEXT_ELEMENTS or stack[-1].name == "style":
            stack[-1].children.append(data)

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = characters
    try:
        parser.Parse(text, True)
    except expat.ExpatError as e:
        raise InvalidSvgError(f"SVG does not parse: {e}") from e
    if not root:
        raise InvalidSvgError("SVG has no root element")
    rules: List[_StyleRule] = []
    for sheet in stylesheets:
        css = "".join(child for child in sheet.children if isinstance(child, str))
        rules.extend(_parse_stylesheet(css, report))
    _inline_stylesheet(root[0], rules, report)
    _check_expansion(root[0])
    return root[0]


def _escape_text(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\r", "&#13;")


def _escape_attribute(value: str) -> str:
    return _escape_text(value).replace('"', "&quot;").replace("\t", "&#9;").replace("\n", "&#10;")


def _uses_xlink(element: _Element) -> bool:
    if "xlink:href" in element.attributes:
        return True
    return any(isinstance(child, _Element) and _uses_xlink(child) for child in element.children)


def _serialize(root: _Element) -> str:
    parts: List[str] = []

    def write(element: _Element, namespaces: str) -> None:
        parts.append(f"<{element.name}{namespaces}")
        for key, value in element.attributes.items():
            parts.append(f' {key}="{_escape_attribute(value)}"')
        if not element.children:
            parts.append("/>")
            return
        parts.append(">")
        for child in element.children:
            if isinstance(child, str):
                parts.append(_escape_text(child))
            else:
                write(child, "")
        parts.append(f"</{element.name}>")

    namespaces = f' xmlns="{SVG_NAMESPACE}"'
    if _uses_xlink(root):
        namespaces += f' xmlns:xlink="{XLINK_NAMESPACE}"'
    write(root, namespaces)
    return "".join(parts)


def sanitize_svg_with_report(text: str) -> Tuple[str, SanitizeReport]:
    report = SanitizeReport()
    sanitized = _serialize(_parse(text, report))
    if len(sanitized.encode("utf-8")) > MAX_SVG_BYTES:
        raise InvalidSvgError(f"Sanitized SVG exceeds {MAX_SVG_BYTES} bytes")
    return sanitized, report


def sanitize_svg(text: str) -> str:
    return sanitize_svg_with_report(text)[0]


def _parse_length(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    match = _NUMBER_WITH_UNIT.fullmatch(value)
    if not match:
        return None
    number = float(match.group(1))
    return number if 0 < number <= MAX_SVG_DIMENSION else None


def _parse_view_box(value: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if value is None:
        return None
    fields = value.replace(",", " ").split()
    if len(fields) != 4 or not all(_PLAIN_NUMBER.fullmatch(item) for item in fields):
        return None
    numbers = tuple(float(item) for item in fields)
    if not all(math.isfinite(number) for number in numbers) or numbers[2] <= 0 or numbers[3] <= 0:
        return None
    return numbers


def _info(attributes: Dict[str, str]) -> SvgInfo:
    return SvgInfo(
        width=_parse_length(attributes.get("width")),
        height=_parse_length(attributes.get("height")),
        view_box=_parse_view_box(attributes.get("viewBox")),
    )


def probe_svg(text: str) -> SvgInfo:
    _check_size(text)
    parser = _new_parser()
    found: List[Dict[str, str]] = []

    def start(name: str, attributes: Dict[str, str]) -> None:
        if _svg_local_name(name) != "svg":
            raise InvalidSvgError("SVG root element must be <svg> in the SVG namespace")
        found.append(attributes)
        raise _StopParsing()

    parser.StartElementHandler = start
    try:
        parser.Parse(text, True)
    except _StopParsing:
        pass
    except expat.ExpatError as e:
        raise InvalidSvgError(f"SVG does not parse: {e}") from e
    if not found:
        raise InvalidSvgError("SVG has no root element")
    return _info(found[0])


def _format_number(value: float) -> str:
    rendered = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if rendered in ("", "-0") else rendered


def crop_svg_view_box(text: str, x: float, y: float, width: float, height: float) -> str:
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError("crop rectangle must be finite")
    if width <= 0 or height <= 0:
        raise ValueError("crop rectangle must have a positive size")
    root = _parse(text, SanitizeReport())
    info = _info(root.attributes)
    scale_x = scale_y = 1.0
    if info.view_box is not None:
        if info.width is not None:
            scale_x = info.width / info.view_box[2]
        if info.height is not None:
            scale_y = info.height / info.view_box[3]
    numbers = (x, y, width, height, width * scale_x, height * scale_y)
    rendered = [_format_number(value) for value in numbers]
    if any(abs(value) > MAX_SVG_DIMENSION for value in numbers) or "0" in rendered[2:]:
        raise InvalidSvgError("the cropped SVG size is out of range")
    root.attributes["viewBox"] = " ".join(rendered[:4])
    root.attributes["width"], root.attributes["height"] = rendered[4:]
    return _serialize(root)


def fit_svg(text: str, width: float, height: float) -> str:
    if not all(math.isfinite(value) and 0 < value <= MAX_SVG_DIMENSION for value in (width, height)):
        raise InvalidSvgError("the SVG size is out of range")
    root = _parse(text, SanitizeReport())
    info = _info(root.attributes)
    if info.view_box is None:
        if info.width is None or info.height is None:
            raise InvalidSvgError("the SVG has neither a viewBox nor a size to fit")
        root.attributes["viewBox"] = f"0 0 {_format_number(info.width)} {_format_number(info.height)}"
    root.attributes["width"], root.attributes["height"] = _format_number(width), _format_number(height)
    return _serialize(root)

vector_format_registry.register(
    VectorFormat(
        extension=".svg",
        mime_type="image/svg+xml",
        sanitize=sanitize_svg,
        probe=probe_svg,
        sanitize_with_report=sanitize_svg_with_report,
    )
)
