import time
import xml.etree.ElementTree as ET

import pytest

from src.platform.filesystem.vector_formats import (
    ALLOWED_ELEMENTS,
    MAX_SVG_BYTES,
    MAX_SVG_DEPTH,
    MAX_SVG_ELEMENTS,
    MAX_SVG_STYLE_RULES,
    InvalidSvgError,
    SvgInfo,
    crop_svg_view_box,
    fit_svg,
    probe_svg,
    sanitize_svg,
    sanitize_svg_with_report,
    vector_format_registry,
)

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
OPEN = f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="1024" height="1024" viewBox="0 0 1024 1024">'
CLOSE = "</svg>"

FORBIDDEN_IN_OUTPUT = (
    "<script", "script>", "onload", "onclick", "onerror", "onbegin", "foreignobject", "javascript:",
    "http:", "https:", "data:", "//evil", "<style", "<image", "<iframe", "<animate", "<set",
    "<a ", "<a>", "xhtml", "evil",
)


def _wrap(body: str) -> str:
    return f"{OPEN}{body}{CLOSE}"


ATTACKS = {
    "script element": _wrap('<script>alert(1)</script><rect width="1" height="1"/>'),
    "script in a nested group": _wrap('<g><g><script type="text/javascript">alert(1)</script></g></g>'),
    "script as cdata": _wrap('<script><![CDATA[alert(1)]]></script>'),
    "onload on root": f'<svg xmlns="{SVG_NS}" onload="alert(1)"><rect width="1" height="1"/></svg>',
    "onclick on shape": _wrap('<rect width="1" height="1" onclick="alert(1)"/>'),
    "mixed case handler": _wrap('<rect width="1" height="1" OnLoad="alert(1)" ONCLICK="alert(1)"/>'),
    "onbegin": _wrap('<g onbegin="alert(1)"><rect width="1" height="1"/></g>'),
    "foreignObject": _wrap(
        '<foreignObject width="10" height="10"><body xmlns="http://www.w3.org/1999/xhtml">'
        '<img src="x" onerror="alert(1)"/></body></foreignObject>'
    ),
    "external href on use": _wrap('<use href="https://evil.example/sprite.svg#a"/>'),
    "external xlink:href on use": _wrap('<use xlink:href="http://evil.example/sprite.svg#a"/>'),
    "javascript href": _wrap('<use href="javascript:alert(1)"/>'),
    "javascript xlink:href": _wrap('<use xlink:href=" javascript:alert(1)"/>'),
    "data href": _wrap('<use href="data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="/>'),
    "entity-encoded javascript href": _wrap('<use href="&#106;avascript:alert(1)"/>'),
    "gradient href external": _wrap('<linearGradient id="g" href="https://evil.example/g.svg#x"/>'),
    "external url in fill": _wrap('<rect width="1" height="1" fill="url(https://evil.example/p.svg#x)"/>'),
    "external url in filter": _wrap('<rect width="1" height="1" filter="url(//evil.example/f.svg#x)"/>'),
    "local and external url": _wrap('<rect width="1" height="1" fill="url(#a) url(http://evil.example/)"/>'),
    "quoted external url": _wrap("""<rect width="1" height="1" fill="url('http://evil.example/')"/>"""),
    "uppercase url": _wrap('<rect width="1" height="1" fill="URL(http://evil.example/)"/>'),
    "escaped url": _wrap('<rect width="1" height="1" fill="u\\72l(http://evil.example/)"/>'),
    "comment-split url": _wrap('<rect width="1" height="1" style="fill:url/**/(http://evil.example/)"/>'),
    "external url in style": _wrap('<rect width="1" height="1" style="fill:url(http://evil.example/x)"/>'),
    "javascript url in style": _wrap('<rect width="1" height="1" style="fill:url(javascript:alert(1))"/>'),
    "image-set in style": _wrap('<rect width="1" height="1" style="mask:image-set(\'http://evil.example/\' 1x)"/>'),
    "unknown style property": _wrap('<rect width="1" height="1" style="behavior:url(evil.htc)"/>'),
    "style element": _wrap('<style>@import url(http://evil.example/x.css); rect{fill:red}</style>'),
    "style rule with external url": _wrap(
        '<style>.a{fill:url(http://evil.example/p.svg#x)}</style><rect class="a" width="1" height="1"/>'
    ),
    "style rule with escaped url": _wrap(
        '<style>.a{fill:u\\72l(http://evil.example/)}</style><rect class="a" width="1" height="1"/>'
    ),
    "style rule with unknown property": _wrap(
        '<style>rect{behavior:url(evil.htc);-moz-binding:url(http://evil.example/)}</style>'
        '<rect width="1" height="1"/>'
    ),
    "style rule breaking out of the block": _wrap(
        '<style>.a{fill:red}} @import url(http://evil.example/x.css); .b{fill:url(//evil)}</style>'
        '<rect class="a b" width="1" height="1"/>'
    ),
    "style rule with a font-face": _wrap(
        '<style>@font-face{font-family:x;src:url(http://evil.example/f.woff)} text{font-family:x}</style>'
        '<text>t</text>'
    ),
    "image element": _wrap('<image href="https://evil.example/x.png" width="1" height="1"/>'),
    "image with data uri": _wrap('<image xlink:href="data:image/png;base64,AAAA" width="1" height="1"/>'),
    "iframe element": _wrap('<iframe src="https://evil.example/"/>'),
    "anchor element": _wrap('<a href="javascript:alert(1)"><rect width="1" height="1"/></a>'),
    "animate rewriting href": _wrap(
        '<use id="u" href="#a"><animate attributeName="href" to="javascript:alert(1)" begin="0s"/></use>'
    ),
    "set rewriting href": _wrap(
        '<use href="#a"><set attributeName="xlink:href" to="javascript:alert(1)"/></use>'
    ),
    "animateTransform and animateMotion": _wrap(
        '<g><animateTransform attributeName="transform" type="rotate" from="0" to="360" dur="evil"/>'
        '<animateMotion path="M0 0" dur="evil"/></g>'
    ),
    "uppercase script tag": _wrap('<SCRIPT>alert(1)</SCRIPT><Script>alert(1)</Script>'),
    "uppercase foreignObject": _wrap('<FOREIGNOBJECT><div>evil</div></FOREIGNOBJECT>'),
    "script under an svg-bound prefix": _wrap(
        f'<s:script xmlns:s="{SVG_NS}">alert(1)</s:script>'
    ),
    "xhtml script under a prefix": _wrap(
        '<h:script xmlns:h="http://www.w3.org/1999/xhtml">alert(1)</h:script>'
    ),
    "default namespace switched to xhtml": _wrap(
        '<g><script xmlns="http://www.w3.org/1999/xhtml">alert(1)</script></g>'
    ),
    "foreign namespace path": _wrap('<x:path xmlns:x="https://evil.example/ns" d="M0 0"/>'),
    "xlink prefix rebound": _wrap(
        '<use xmlns:xlink="https://evil.example/ns" xlink:href="#a"/>'
    ),
    "href under a stray xlink prefix": _wrap(
        f'<use xmlns:q="{XLINK_NS}" q:href="https://evil.example/x.svg#a"/>'
    ),
    "foreign namespace attribute": _wrap(
        '<rect xmlns:ev="http://www.w3.org/2001/xml-events" ev:event="click" width="1" height="1"/>'
    ),
    "processing instruction stylesheet": (
        '<?xml-stylesheet type="text/css" href="https://evil.example/x.css"?>'
        + _wrap('<rect width="1" height="1"/>')
    ),
    "comment payload": _wrap('<!-- <script>alert(1)</script> --><rect width="1" height="1"/>'),
    "feImage filter": _wrap('<filter id="f"><feImage href="https://evil.example/x.png"/></filter>'),
    "switch and metadata": _wrap(
        '<metadata><x:evil xmlns:x="https://evil.example/ns"/></metadata>'
        '<switch><foreignObject><div>evil</div></foreignObject></switch>'
    ),
}


INERT_PAYLOADS = {
    "text that looks like markup": _wrap('<text>&lt;script&gt;alert(1)&lt;/script&gt;</text>'),
    "cdata text that looks like markup": _wrap('<text><![CDATA[<img src=x onerror=alert(1)>]]></text>'),
    "attribute breaking out of quotes": _wrap('<rect id="a&quot; onload=&quot;go" width="1" height="1"/>'),
}


def _parsed(svg: str) -> ET.Element:
    return ET.fromstring(svg)


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_attack_is_neutralized(name):
    sanitized = sanitize_svg(ATTACKS[name])

    lowered = sanitized.replace(f' xmlns="{SVG_NS}"', "").replace(f' xmlns:xlink="{XLINK_NS}"', "").lower()
    for fragment in FORBIDDEN_IN_OUTPUT:
        assert fragment not in lowered, f"{name}: {fragment!r} survived in {sanitized}"

    root = _parsed(sanitized)
    assert root.tag == f"{{{SVG_NS}}}svg"
    for element in root.iter():
        namespace, _, local = element.tag[1:].partition("}")
        assert namespace == SVG_NS
        assert local in ALLOWED_ELEMENTS
        for key, value in element.attrib.items():
            assert not key.lower().startswith("on")
            if key in ("href", f"{{{XLINK_NS}}}href"):
                assert value.startswith("#")


def test_attribute_quote_breakout_stays_one_attribute():
    sanitized = sanitize_svg(INERT_PAYLOADS["attribute breaking out of quotes"])

    rect = _parsed(sanitized).find(f"{{{SVG_NS}}}rect")
    assert rect.get("id") == 'a" onload="go'
    assert set(rect.attrib) == {"id", "width", "height"}


def test_markup_inside_text_stays_text():
    sanitized = sanitize_svg(INERT_PAYLOADS["cdata text that looks like markup"])

    text = _parsed(sanitized).find(f"{{{SVG_NS}}}text")
    assert text.text == "<img src=x onerror=alert(1)>"
    assert len(list(text)) == 0


def test_escaped_markup_in_text_is_not_turned_into_elements():
    sanitized = sanitize_svg(INERT_PAYLOADS["text that looks like markup"])

    assert "<script" not in sanitized
    text = _parsed(sanitized).find(f"{{{SVG_NS}}}text")
    assert text.text == "<script>alert(1)</script>"
    assert len(list(text)) == 0


def test_safe_siblings_of_a_dropped_attribute_are_kept():
    sanitized = sanitize_svg(_wrap('<rect width="3" height="4" fill="#f00" onclick="alert(1)"/>'))

    rect = _parsed(sanitized).find(f"{{{SVG_NS}}}rect")
    assert rect.attrib == {"width": "3", "height": "4", "fill": "#f00"}


def test_style_keeps_safe_declarations_and_local_urls():
    sanitized = sanitize_svg(_wrap(
        '<rect width="1" height="1" style="fill:url(#g); stroke:url(http://evil.example/); '
        'stroke-width:2; behavior:x; opacity:.5"/>'
    ))

    rect = _parsed(sanitized).find(f"{{{SVG_NS}}}rect")
    assert rect.get("style") == "fill:url(#g);stroke-width:2;opacity:.5"


def test_internal_references_are_kept():
    sanitized = sanitize_svg(_wrap(
        '<defs><path id="a" d="M0 0"/></defs><use href="#a"/><use xlink:href="#a"/>'
        '<rect width="1" height="1" fill="url(#a)" clip-path="url(\'#a\')"/>'
    ))

    root = _parsed(sanitized)
    uses = root.findall(f"{{{SVG_NS}}}use")
    assert uses[0].get("href") == "#a"
    assert uses[1].get(f"{{{XLINK_NS}}}href") == "#a"
    rect = root.find(f"{{{SVG_NS}}}rect")
    assert rect.get("fill") == "url(#a)"
    assert rect.get("clip-path") == "url('#a')"


REFUSED = {
    "doctype": f'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" '
               f'"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">{OPEN}{CLOSE}',
    "internal entity": f'<!DOCTYPE svg [<!ENTITY x "<script>alert(1)</script>">]>{OPEN}<text>&x;</text>{CLOSE}',
    "external entity": f'<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/passwd">]>{OPEN}<text>&x;</text>{CLOSE}',
    "parameter entity": f'<!DOCTYPE svg [<!ENTITY % p SYSTEM "http://evil.example/x.dtd"> %p;]>{OPEN}{CLOSE}',
    "billion laughs": (
        '<?xml version="1.0"?><!DOCTYPE lolz ['
        '<!ENTITY lol "lol">'
        + "".join(
            f'<!ENTITY lol{i} "{("&lol" + (str(i - 1) if i > 1 else "") + ";") * 10}">'
            for i in range(1, 10)
        )
        + f']>{OPEN}<text>&lol9;</text>{CLOSE}'
    ),
    "undeclared entity": f"{OPEN}<text>&nbsp;</text>{CLOSE}",
    "html root": '<html xmlns="http://www.w3.org/1999/xhtml"><body/></html>',
    "svg root in xhtml namespace": '<svg xmlns="http://www.w3.org/1999/xhtml"><script>alert(1)</script></svg>',
    "uppercase svg root": f'<SVG xmlns="{SVG_NS}"><rect width="1" height="1"/></SVG>',
    "unbound prefix": f'{OPEN}<x:script>alert(1)</x:script>{CLOSE}',
    "not xml": "<svg><rect></svg>",
    "empty": "",
    "bytes are not text": b"<svg/>",
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_hostile_document_is_refused(name):
    with pytest.raises(InvalidSvgError):
        sanitize_svg(REFUSED[name])


@pytest.mark.parametrize("name", ["doctype", "internal entity", "billion laughs", "svg root in xhtml namespace"])
def test_probe_refuses_hostile_documents_too(name):
    with pytest.raises(InvalidSvgError):
        probe_svg(REFUSED[name])


def test_oversized_document_is_refused():
    padding = "<g/>" * (MAX_SVG_BYTES // 4 + 1)
    with pytest.raises(InvalidSvgError, match="bytes"):
        sanitize_svg(_wrap(padding))


def test_too_many_elements_is_refused():
    with pytest.raises(InvalidSvgError, match="elements"):
        sanitize_svg(_wrap("<g/>" * MAX_SVG_ELEMENTS))


def test_too_deep_nesting_is_refused():
    with pytest.raises(InvalidSvgError, match="deeper"):
        sanitize_svg(_wrap("<g>" * MAX_SVG_DEPTH + "</g>" * MAX_SVG_DEPTH))


def test_limits_count_dropped_elements_too():
    with pytest.raises(InvalidSvgError, match="elements"):
        sanitize_svg(_wrap("<script>" + "<b/>" * MAX_SVG_ELEMENTS + "</script>"))


MODEL_LIKE_SVG = f"""<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="1024" height="1024" viewBox="0 0 1024 1024">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1" gradientUnits="objectBoundingBox">
      <stop offset="0" stop-color="#8ec5ff"/>
      <stop offset="1" stop-color="#e0f0ff" stop-opacity="0.8"/>
    </linearGradient>
    <radialGradient id="sun" cx="0.5" cy="0.5" r="0.5" fx="0.4" fy="0.4">
      <stop offset="0%" stop-color="#fff7a8"/>
      <stop offset="100%" stop-color="#ffb000"/>
    </radialGradient>
    <g id="leaf"><path d="M0,0 C10,-20 30,-20 40,0 C30,20 10,20 0,0 Z" fill="#3a8a3a"/></g>
  </defs>
  <rect x="0" y="512" width="1024" height="512" fill="#7f7f7f"/>
  <rect x="0" y="0" width="1024" height="512" fill="url(#sky)"/>
  <circle cx="820" cy="140" r="70" fill="url(#sun)"/>
  <ellipse cx="512" cy="900" rx="400" ry="60" fill="#2f6f2f" opacity="0.9"/>
  <g id="tree" transform="translate(300 600)">
    <line x1="0" y1="0" x2="0" y2="200" stroke="#5b3a1e" stroke-width="18" stroke-linecap="round"/>
    <polyline points="0,40 -40,0 -60,-30" fill="none" stroke="#5b3a1e" stroke-width="6"/>
    <polygon points="-80,0 80,0 0,-180" fill="#2e7d32" fill-rule="evenodd"/>
    <use href="#leaf" x="20" y="-60" transform="rotate(-20)"/>
    <use xlink:href="#leaf" x="-60" y="-40"/>
  </g>
  <text x="512" y="980" font-size="48" font-family="'DejaVu Sans', sans-serif" text-anchor="middle" fill="#222">Hello <tspan font-weight="bold" dx="4">world</tspan> &amp; co</text>
</svg>"""


def _canonical(element: ET.Element):
    text = (element.text or "").strip()
    tail = (element.tail or "").strip()
    return (element.tag, dict(element.attrib), text, tail, [_canonical(child) for child in element])


def test_model_like_svg_comes_out_unchanged():
    sanitized = sanitize_svg(MODEL_LIKE_SVG)

    assert _canonical(_parsed(sanitized)) == _canonical(_parsed(MODEL_LIKE_SVG))


@pytest.mark.parametrize("document", [
    MODEL_LIKE_SVG,
    f'<svg xmlns="{SVG_NS}"><text font-family="a&#13;b&#10;c&#9;d">one&#13;two\nthree</text></svg>',
])
def test_sanitize_is_idempotent(document):
    once = sanitize_svg(document)

    assert sanitize_svg(once) == once


def test_a_lone_surrogate_is_refused():
    with pytest.raises(InvalidSvgError, match="Unicode"):
        sanitize_svg(f'<svg xmlns="{SVG_NS}"><text>\ud800</text></svg>')


def test_sanitized_output_declares_xlink_only_when_used():
    without = sanitize_svg(f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}"><use href="#a"/></svg>')
    with_xlink = sanitize_svg(f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}"><use xlink:href="#a"/></svg>')

    assert "xmlns:xlink" not in without
    assert f'xmlns:xlink="{XLINK_NS}"' in with_xlink
    _parsed(without)
    _parsed(with_xlink)


def test_root_without_namespace_is_accepted_and_given_one():
    sanitized = sanitize_svg('<svg width="10" height="10"><rect width="1" height="1"/></svg>')

    assert _parsed(sanitized).tag == f"{{{SVG_NS}}}svg"


def test_probe_reads_size_and_view_box():
    assert probe_svg(MODEL_LIKE_SVG) == SvgInfo(width=1024.0, height=1024.0, view_box=(0.0, 0.0, 1024.0, 1024.0))


@pytest.mark.parametrize("attributes,expected", [
    ('width="300px" height="150" viewBox="0,0,600,300"', SvgInfo(300.0, 150.0, (0.0, 0.0, 600.0, 300.0))),
    ('width="100%" height="2em"', SvgInfo(None, None, None)),
    ('viewBox="0 0 0 10"', SvgInfo(None, None, None)),
    ('viewBox="0 0 10"', SvgInfo(None, None, None)),
    ('viewBox="a b c d"', SvgInfo(None, None, None)),
    ('viewBox="0 0 1_0 ١٠"', SvgInfo(None, None, None)),
    ('width="-7" height="0"', SvgInfo(None, None, None)),
    ('width="1e300" height="1000001"', SvgInfo(None, None, None)),
    ('width="1e6" height=".5"', SvgInfo(1000000.0, 0.5, None)),
    ('', SvgInfo(None, None, None)),
])
def test_probe_tolerates_missing_or_relative_dimensions(attributes, expected):
    assert probe_svg(f'<svg xmlns="{SVG_NS}" {attributes}/>') == expected


def test_crop_sets_view_box_and_keeps_scale():
    cropped = crop_svg_view_box(MODEL_LIKE_SVG, 0, 256, 1024, 512)

    assert probe_svg(cropped) == SvgInfo(width=1024.0, height=512.0, view_box=(0.0, 256.0, 1024.0, 512.0))
    original = _canonical(_parsed(MODEL_LIKE_SVG))
    after = _canonical(_parsed(cropped))
    assert after[4] == original[4]


def test_crop_scales_size_with_the_view_box():
    svg = f'<svg xmlns="{SVG_NS}" width="2048" height="2048" viewBox="0 0 1024 1024"/>'

    cropped = crop_svg_view_box(svg, 128.5, 0, 767, 1024)

    assert probe_svg(cropped) == SvgInfo(width=1534.0, height=2048.0, view_box=(128.5, 0.0, 767.0, 1024.0))


def test_crop_without_size_uses_view_box_units():
    cropped = crop_svg_view_box(f'<svg xmlns="{SVG_NS}"/>', 10, 20, 30.25, 40)

    assert probe_svg(cropped) == SvgInfo(width=30.25, height=40.0, view_box=(10.0, 20.0, 30.25, 40.0))


def test_crop_sanitizes_as_well():
    cropped = crop_svg_view_box(ATTACKS["script element"], 0, 0, 10, 10)

    assert "script" not in cropped


@pytest.mark.parametrize("rect", [(0, 0, 0, 10), (0, 0, 10, -1), (float("nan"), 0, 1, 1), (0, 0, float("inf"), 1)])
def test_crop_rejects_degenerate_rectangles(rect):
    with pytest.raises(ValueError):
        crop_svg_view_box(MODEL_LIKE_SVG, *rect)


@pytest.mark.parametrize("svg,rect", [
    (f'<svg xmlns="{SVG_NS}" width="1000000" height="10" viewBox="0 0 1e-300 10"/>', (0, 0, 5, 5)),
    (MODEL_LIKE_SVG, (0, 0, 1e-7, 5)),
    (MODEL_LIKE_SVG, (1e300, 0, 5, 5)),
])
def test_crop_refuses_a_rectangle_or_a_size_out_of_range(svg, rect):
    with pytest.raises(InvalidSvgError, match="out of range"):
        crop_svg_view_box(svg, *rect)


def _large_svg(target_bytes: int) -> str:
    shapes = []
    size = len(OPEN) + len(CLOSE)
    index = 0
    while size < target_bytes:
        shape = (
            f'<path id="p{index}" d="M{index % 1024},{index % 997} C10,20 30,40 50,60 L70,80 Z" '
            f'fill="url(#g{index % 7})" stroke="#{index % 4096:03x}" stroke-width="1.5" '
            f'transform="translate({index % 13} {index % 17})"/>'
        )
        shapes.append(shape)
        size += len(shape)
        index += 1
    return OPEN + "".join(shapes) + CLOSE


def test_sanitizing_a_200kb_svg_is_fast():
    document = _large_svg(200 * 1024)
    assert len(document) >= 200 * 1024

    started = time.perf_counter()
    sanitized = sanitize_svg(document)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, f"sanitizing 200 KB took {elapsed:.3f}s"
    assert len(_parsed(sanitized)) == document.count("<path ")


@pytest.mark.parametrize("attribute", ['d="M0 0{run}"', 'id="a{run}"', 'style="fill:a{run}"'])
def test_a_long_unbroken_value_is_sanitized_in_linear_time(attribute):
    document = _wrap(f"<path {attribute.format(run='-1' * 100_000)}/>")

    started = time.perf_counter()
    sanitized = sanitize_svg(document)
    elapsed = time.perf_counter() - started

    assert elapsed < 2.0, f"sanitizing a 200 KB value took {elapsed:.3f}s"
    assert sanitized.count("-1") == 100_000


@pytest.mark.parametrize("value", ["1url(http://evil.example/x)", "-url(//evil.example/x)", "x-image-set(a)"])
def test_a_function_name_glued_to_other_characters_is_dropped(value):
    sanitized = sanitize_svg(_wrap(f'<rect width="1" height="1" fill="{value}"/>'))

    assert "evil" not in sanitized
    assert "fill" not in sanitized


def test_svg_is_registered_as_a_vector_format():
    fmt = vector_format_registry.get(".SVG")

    assert fmt is not None
    assert fmt.mime_type == "image/svg+xml"
    assert fmt.sanitize is sanitize_svg
    assert vector_format_registry.is_registered("svg")
    assert not vector_format_registry.is_registered(".png")


def _rect_style(svg: str, index: int = 0) -> str:
    rects = [element for element in _parsed(svg).iter(f"{{{SVG_NS}}}rect")]
    return rects[index].get("style")


def test_style_rules_are_inlined_on_the_elements_they_match():
    sanitized = sanitize_svg(_wrap(
        "<style>/* c */ rect{stroke:blue} .a{fill:red} #b{fill:green} .c, circle{opacity:.5}</style>"
        '<rect class="a" width="1" height="1"/>'
        '<rect class="a" id="b" width="1" height="1"/>'
        '<rect class="a c" width="1" height="1" style="fill:yellow"/>'
        '<circle r="1"/>'
    ))

    assert "<style" not in sanitized
    assert _rect_style(sanitized, 0) == "stroke:blue;fill:red"
    assert _rect_style(sanitized, 1) == "stroke:blue;fill:green"
    assert _rect_style(sanitized, 2) == "stroke:blue;opacity:.5;fill:yellow"
    circle = next(_parsed(sanitized).iter(f"{{{SVG_NS}}}circle"))
    assert circle.get("style") == "opacity:.5"


def test_typed_class_selectors_only_match_their_element():
    sanitized = sanitize_svg(_wrap(
        '<style>path.a{fill:red}</style><rect class="a" width="1" height="1"/><path class="a" d="M0 0"/>'
    ))

    assert _rect_style(sanitized) is None
    path = next(_parsed(sanitized).iter(f"{{{SVG_NS}}}path"))
    assert path.get("style") == "fill:red"


def test_unsupported_selectors_and_at_rules_are_dropped_and_counted():
    sanitized, report = sanitize_svg_with_report(_wrap(
        "<style>@media print{rect{fill:red}} g rect{fill:red} rect:hover{fill:red} .a{fill:blue}</style>"
        '<g><rect class="a" width="1" height="1"/></g>'
    ))

    assert _rect_style(sanitized) == "fill:blue"
    assert report.removed_style_rules == 3
    assert report.inlined_style_rules == 1


def test_font_shorthand_survives_in_style():
    sanitized = sanitize_svg(_wrap('<text style="font:italic 12px serif">t</text>'))

    text = next(_parsed(sanitized).iter(f"{{{SVG_NS}}}text"))
    assert text.get("style") == "font:italic 12px serif"


def test_report_counts_what_was_removed():
    _, report = sanitize_svg_with_report(_wrap(
        '<script>alert(1)</script><rect onclick="x" width="1" height="1" style="fill:red;behavior:x"/>'
    ))

    assert report.removed_elements == 1
    assert report.removed_attributes == 1
    assert report.removed_declarations == 1
    assert report.removed > 0


def test_a_clean_svg_reports_nothing_removed():
    _, report = sanitize_svg_with_report(_wrap('<rect width="1" height="1" fill="red"/>'))

    assert report.removed == 0


def _use_bomb(levels: int, fan_out: int) -> str:
    body = ['<defs><rect id="l0" width="1" height="1"/>']
    for level in range(1, levels + 1):
        uses = "".join(f'<use href="#l{level - 1}"/>' for _ in range(fan_out))
        body.append(f'<g id="l{level}">{uses}</g>')
    body.append(f'</defs><use href="#l{levels}"/>')
    return _wrap("".join(body))


def test_use_expansion_bomb_is_refused():
    started = time.monotonic()
    with pytest.raises(InvalidSvgError, match="expands"):
        sanitize_svg(_use_bomb(levels=10, fan_out=10))
    assert time.monotonic() - started < 5


def test_moderate_use_reuse_is_kept():
    sanitized = sanitize_svg(_use_bomb(levels=3, fan_out=10))

    assert sanitized.count("<use") == 31


def test_use_cycle_is_refused():
    with pytest.raises(InvalidSvgError, match="cycle"):
        sanitize_svg(_wrap('<g id="a"><use href="#b"/></g><g id="b"><use href="#a"/></g>'))


def test_use_referencing_itself_is_refused():
    with pytest.raises(InvalidSvgError, match="cycle"):
        sanitize_svg(_wrap('<g id="a"><use href="#a"/></g>'))


def test_a_use_chain_is_measured_by_what_it_renders():
    def chain(length: int) -> str:
        links = ['<rect id="u0" width="1" height="1"/>']
        links += [f'<use id="u{index}" href="#u{index - 1}"/>' for index in range(1, length)]
        return _wrap("".join(links))

    assert sanitize_svg(chain(600)).count("<use") == 599
    with pytest.raises(InvalidSvgError, match="expands"):
        sanitize_svg(chain(3000))


def test_filter_radius_and_region_are_bounded():
    sanitized, report = sanitize_svg_with_report(_wrap(
        '<filter id="f" x="-10%" width="100000%" height="120%">'
        '<feGaussianBlur stdDeviation="5 1e9"/><feMorphology radius="99999"/></filter>'
        '<filter id="g" filterUnits="userSpaceOnUse" width="2048" height="1e12"/>'
        '<pattern id="p" width="1e6" height="0.5"/>'
    ))

    root = _parsed(sanitized)
    filters = list(root.iter(f"{{{SVG_NS}}}filter"))
    assert filters[0].get("x") == "-10%"
    assert filters[0].get("width") is None
    assert filters[0].get("height") == "120%"
    assert next(root.iter(f"{{{SVG_NS}}}feGaussianBlur")).get("stdDeviation") is None
    assert next(root.iter(f"{{{SVG_NS}}}feMorphology")).get("radius") is None
    assert filters[1].get("width") == "2048"
    assert filters[1].get("height") is None
    pattern = next(root.iter(f"{{{SVG_NS}}}pattern"))
    assert pattern.get("width") is None
    assert pattern.get("height") == "0.5"
    assert report.removed_attributes == 5


def test_too_many_style_rules_is_refused():
    rules = "".join(f".c{index}{{fill:red}}" for index in range(MAX_SVG_STYLE_RULES + 1))
    with pytest.raises(InvalidSvgError, match="rules"):
        sanitize_svg(_wrap(f"<style>{rules}</style>"))


def test_decoy_duplicate_ids_do_not_hide_a_use_bomb():
    ladder = ['<defs><rect id="l0" width="1" height="1"/>']
    for level in range(1, 11):
        uses = "".join(f'<use href="#l{level - 1}"/>' for _ in range(10))
        ladder.append(f'<g id="l{level}">{uses}</g>')
    ladder.append("</defs>")
    decoys = "<defs>" + "".join(f'<g id="l{level}"/>' for level in range(11)) + "</defs>"
    started = time.monotonic()
    with pytest.raises(InvalidSvgError, match="expands"):
        sanitize_svg(_wrap("".join(ladder) + decoys + '<use href="#l10"/>'))
    assert time.monotonic() - started < 5


def test_a_self_cycle_behind_a_duplicate_id_is_refused():
    with pytest.raises(InvalidSvgError, match="cycle"):
        sanitize_svg(_wrap('<g id="a"><use href="#a"/></g><g id="a"/>'))


def test_later_duplicate_ids_are_dropped_and_counted():
    sanitized, report = sanitize_svg_with_report(_wrap(
        '<rect id="a" width="1" height="1"/><rect id="a" width="2" height="2"/>'
    ))

    rects = list(_parsed(sanitized).iter(f"{{{SVG_NS}}}rect"))
    assert rects[0].get("id") == "a"
    assert rects[1].get("id") is None
    assert report.removed_attributes == 1


def test_repeated_declarations_in_a_rule_are_collapsed():
    declarations = ";".join(["fill:red"] * 40_000 + ["fill:blue"])
    paths = '<path d="M0 0"/>' * 8_000
    started = time.monotonic()
    sanitized = sanitize_svg(_wrap(f"<style>path{{{declarations}}}</style>{paths}"))
    assert time.monotonic() - started < 5
    assert next(_parsed(sanitized).iter(f"{{{SVG_NS}}}path")).get("style") == "fill:blue"


def test_inlining_that_outgrows_the_size_limit_is_refused():
    family = "a" * 100_000
    paths = '<path d="M0 0"/>' * 3_000
    started = time.monotonic()
    with pytest.raises(InvalidSvgError, match="bytes"):
        sanitize_svg(_wrap(f"<style>path{{font-family:{family}}}</style>{paths}"))
    assert time.monotonic() - started < 5


def test_pattern_references_are_charged_for_what_they_render():
    children = '<rect width="1" height="1"/>' * 40_000
    rects = '<rect width="1" height="1" fill="url(#p)"/>' * 5_000
    with pytest.raises(InvalidSvgError, match="expands"):
        sanitize_svg(_wrap(f'<defs><pattern id="p">{children}</pattern></defs>{rects}'))


def test_moderate_pattern_and_gradient_reuse_is_kept():
    rects = '<rect width="1" height="1" fill="url(#p)" stroke="url(#g)"/>' * 1_000
    sanitized = sanitize_svg(_wrap(
        '<defs><pattern id="p" width="2" height="2"><rect width="1" height="1"/></pattern>'
        '<linearGradient id="g"><stop offset="0"/><stop offset="1"/></linearGradient></defs>'
        f"{rects}"
    ))

    assert sanitized.count('fill="url(#p)"') == 1_000


def test_a_pattern_painting_itself_is_refused():
    with pytest.raises(InvalidSvgError, match="cycle"):
        sanitize_svg(_wrap('<pattern id="p"><rect width="1" height="1" fill="url(#p)"/></pattern>'))


def test_fit_keeps_the_drawing_and_sets_the_display_size():
    fitted = fit_svg(f'<svg xmlns="{SVG_NS}" width="1068" height="756"><path d="M0 0H1068"/></svg>', 267, 189)
    info = probe_svg(fitted)
    assert info.view_box == (0, 0, 1068, 756)
    assert (info.width, info.height) == (267, 189)
    assert '<path d="M0 0H1068"' in fitted


def test_fit_keeps_an_existing_view_box():
    fitted = fit_svg(f'<svg xmlns="{SVG_NS}" viewBox="10 20 30 40" width="3" height="4"><rect/></svg>', 60, 80)
    assert probe_svg(fitted).view_box == (10, 20, 30, 40)
    assert (probe_svg(fitted).width, probe_svg(fitted).height) == (60, 80)


@pytest.mark.parametrize("size", [(0, 10), (10, -1), (float("nan"), 10), (10, 10 ** 9)])
def test_fit_refuses_a_size_out_of_range(size):
    with pytest.raises(InvalidSvgError, match="out of range"):
        fit_svg(f'<svg xmlns="{SVG_NS}" width="10" height="10"/>', *size)


def test_fit_refuses_an_svg_without_any_size():
    with pytest.raises(InvalidSvgError, match="neither a viewBox nor a size"):
        fit_svg(f'<svg xmlns="{SVG_NS}"><rect/></svg>', 10, 10)


@pytest.mark.parametrize("href", ["href", "xlink:href"])
def test_a_pattern_inheriting_its_children_through_href_is_charged(href):
    children = '<rect width="1" height="1"/>' * 40_000
    rects = '<rect width="1" height="1" fill="url(#e)"/>' * 5_000
    with pytest.raises(InvalidSvgError, match="expands"):
        sanitize_svg(_wrap(
            f'<defs><pattern id="b">{children}</pattern><pattern id="c" {href}="#b"/>'
            f'<pattern id="e" {href}="#c"/></defs>{rects}'
        ))


def test_a_pattern_href_cycle_is_refused():
    with pytest.raises(InvalidSvgError, match="cycle"):
        sanitize_svg(_wrap('<pattern id="a" href="#b"/><pattern id="b" href="#a"/>'))


def test_a_small_inherited_pattern_is_kept():
    rects = '<rect width="1" height="1" fill="url(#e)"/>' * 100
    sanitized = sanitize_svg(_wrap(
        '<defs><pattern id="b" width="2" height="2"><rect width="1" height="1"/></pattern>'
        f'<pattern id="e" href="#b"/></defs>{rects}'
    ))
    assert 'href="#b"' in sanitized
