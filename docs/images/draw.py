"""Draws the README's images, each in a light and a dark version: python docs/images/draw.py"""

from html import escape
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

HERE = Path(__file__).parent
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
LIGHT = {"card": "#ffffff", "line": "#d0d7de", "text": "#1f2328", "muted": "#59636e", "arrow": "#818b98",
         "ours": "#eef0ff", "ours_line": "#4f46e5", "ours_text": "#3730a3", "quiet": "#f3f4f6", "on_accent": "#ffffff",
         "bad": "#ffebe9", "bad_line": "#cf222e", "bad_text": "#a40e26",
         "red": "#d1495b", "teal": "#0f8b8d", "gold": "#b7791f"}
DARK = {"card": "#151b23", "line": "#3d444d", "text": "#f0f6fc", "muted": "#9198a1", "arrow": "#7d8590",
        "ours": "#1c1d3a", "ours_line": "#8b87ff", "ours_text": "#c3c1ff", "quiet": "#1c222b", "on_accent": "#0d1117",
        "bad": "#2d1518", "bad_line": "#f85149", "bad_text": "#ff9a94",
        "red": "#ff8593", "teal": "#4fd1c5", "gold": "#e3b341"}


class Drawing:
    def __init__(self, width, height, title, colors):
        self.size, self.title, self.c = (width, height), title, colors
        self.parts = []

    def add(self, markup):
        self.parts.append(markup)

    def text(self, x, y, value, size=15, color="text", weight=400, anchor="start"):
        self.add(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                 f'fill="{self.c[color]}">{escape(value)}</text>')

    def box(self, x, y, w, h, fill="card", line="line", dash=""):
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{self.c[fill]}" '
                 f'stroke="{self.c[line]}" stroke-width="1.5"{dashed}/>')

    def arrow(self, path, both=False):
        start = ' marker-start="url(#head)"' if both else ""
        self.add(f'<path d="{path}" fill="none" stroke="{self.c["arrow"]}" stroke-width="2"{start} marker-end="url(#head)"/>')

    def step(self, x, y, number):
        self.add(f'<circle cx="{x}" cy="{y}" r="12" fill="{self.c["ours_line"]}"/>')
        self.text(x, y + 5, str(number), 14, "on_accent", 700, "middle")

    def save(self, name):
        w, h = self.size
        head = (f'<marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" fill="{self.c["arrow"]}"/></marker>')
        (HERE / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'font-family="{FONT}">\n<title>{escape(self.title)}</title>\n<defs>{head}</defs>\n'
            + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")


def outage(colors):
    d = Drawing(1040, 300, "An outage with and without SteadyVec", colors)
    start, fails, returns, end = 170, 430, 780, 1030
    d.text(10, 62, "Today", 17, weight=600)
    d.text(10, 84, "Search by meaning", 14, "muted")
    d.box(start, 34, fails - start - 4, 64, "quiet")
    d.text((start + fails) / 2, 72, "Works", 15, anchor="middle")
    d.box(fails, 34, returns - fails - 4, 64, "bad", "bad_line", "6 4")
    d.text((fails + returns) / 2, 72, "Every search fails", 16, "bad_text", 600, "middle")
    d.box(returns, 34, end - returns, 64, "quiet")
    d.text((returns + end) / 2, 72, "Works", 15, anchor="middle")

    d.text(10, 162, "With SteadyVec", 17, "ours_text", 600)
    d.text(10, 184, "Same index", 14, "muted")
    d.box(start, 134, fails - start - 4, 64, "quiet")
    d.text((start + fails) / 2, 172, "Main model", 15, anchor="middle")
    d.box(fails, 134, returns - fails - 4, 64, "ours", "ours_line")
    d.text((fails + returns) / 2, 162, "Backup model", 16, "ours_text", 600, "middle")
    d.text((fails + returns) / 2, 183, "converted to fit your index", 14, "ours_text", anchor="middle")
    d.box(returns, 134, end - returns, 64, "quiet")
    d.text((returns + end) / 2, 162, "Main model", 15, anchor="middle")
    d.text((returns + end) / 2, 183, "and outage writes repaired", 14, "muted", anchor="middle")

    d.arrow(f"M{start} 232H{end}")
    for x, label in ((fails, "Provider goes down"), (returns, "Provider comes back")):
        d.add(f'<path d="M{x - 2} 20V232" stroke="{d.c["arrow"]}" stroke-width="1.5" stroke-dasharray="3 4"/>')
        d.add(f'<circle cx="{x - 2}" cy="232" r="5" fill="{d.c["arrow"]}"/>')
        d.text(x - 2, 262, label, 14, "muted", anchor="middle")
    return d


def flow(colors):
    d = Drawing(1040, 490, "How a request flows through SteadyVec", colors)
    d.box(220, 130, 600, 350, "ours", "ours_line")
    d.text(242, 432, "SteadyVec", 19, "ours_text", 600)
    d.text(242, 456, "one function in your app", 14, "muted")

    d.box(10, 180, 160, 90)
    d.text(30, 218, "Your app", 17, weight=600)
    d.text(30, 243, "sends some text", 14, "muted")
    d.box(230, 10, 190, 72)
    d.text(325, 40, "Main provider", 17, weight=600, anchor="middle")
    d.text(325, 63, "used every day", 14, "muted", anchor="middle")
    d.box(450, 10, 190, 72, dash="5 4")
    d.text(545, 40, "Backup provider", 17, weight=600, anchor="middle")
    d.text(545, 63, "only in an outage", 14, "muted", anchor="middle")
    d.box(880, 160, 150, 190)
    d.text(955, 244, "Your vector", 17, weight=600, anchor="middle")
    d.text(955, 266, "database", 17, weight=600, anchor="middle")
    d.text(955, 292, "no re-indexing", 14, "muted", anchor="middle")

    for x, y, w, h, number, name, what in (
            (240, 160, 170, 130, 1, "Switch", "spots the outage"),
            (450, 220, 150, 80, 2, "Translate", "fits your index"),
            (640, 220, 160, 80, 3, "Check", "can we trust it?"),
            (640, 362, 160, 80, 4, "Outage log", "what was written"),
            (450, 362, 150, 80, 5, "Repair", "main model again")):
        d.box(x, y, w, h, line="ours_line")
        middle = y + h / 2
        d.step(x + 22, middle - 10, number)
        d.text(x + 42, middle - 4, name, 16, weight=600)
        d.text(x + 14, middle + 24, what, 14, "muted")

    d.arrow("M174 225H236")
    d.arrow("M325 156V86", both=True)
    d.arrow("M385 156V118Q385 108 395 108H535Q545 108 545 98V86", both=True)
    d.arrow("M414 190H876")
    d.text(636, 180, "normal days: straight through", 14, "muted", anchor="middle")
    d.arrow("M414 260H446")
    d.arrow("M604 260H636")
    d.arrow("M804 260H876")
    d.arrow("M720 304V358")
    d.arrow("M636 402H604")
    d.arrow("M525 446V450Q525 462 537 462H943Q955 462 955 450V354")
    return d


def turned(points, angle, scale=1.0):
    a = radians(angle)
    return [(scale * (x * cos(a) - y * sin(a)), scale * (x * sin(a) + y * cos(a))) for x, y in points]


def best_turn(points, onto):
    """The angle, in degrees, that best lines up one set of 2D points with another."""
    cross = sum(x * v - y * u for (x, y), (u, v) in zip(points, onto))
    dot = sum(x * u + y * v for (x, y), (u, v) in zip(points, onto))
    return degrees(atan2(cross, dot))


def translation(colors):
    d = Drawing(1040, 400, "Two models' maps of the same texts, lined up", colors)
    topics = (("red", "Refunds", [(-86, -52), (-62, -76), (-50, -44), (-92, -20)]),
              ("teal", "Deliveries", [(58, -58), (88, -34), (48, -24), (94, -72)]),
              ("gold", "Logins", [(-22, 66), (12, 84), (24, 50), (-42, 92)]))
    main = [p for _, _, points in topics for p in points]
    nudges = [(6, -4), (-5, 7), (4, 5), (-7, -3), (5, 6), (-4, -7), (7, 2), (-3, 6), (4, -6), (-6, 3), (3, 7), (6, -5)]
    backup = [(x + dx, y + dy) for (x, y), (dx, dy) in zip(turned(main, 115, 0.92), nudges)]
    translated = turned(backup, best_turn(backup, main))

    panels = ((170, "Main model", "how your index is laid out", main),
              (520, "Backup model", "same texts, different positions", backup),
              (870, "Backup, translated", "lined up with your index again", translated))
    for cx, title, note, points in panels:
        ours = title == "Backup, translated"
        d.box(cx - 160, 64, 320, 290, "ours" if ours else "card", "ours_line" if ours else "line")
        d.text(cx, 26, title, 17, "ours_text" if ours else "text", 600, "middle")
        d.text(cx, 49, note, 14, "muted", anchor="middle")
        if ours:
            for i, (x, y) in enumerate(main):
                d.add(f'<circle cx="{cx + x:.1f}" cy="{209 + y:.1f}" r="11" fill="none" '
                      f'stroke="{d.c[topics[i // 4][0]]}" stroke-width="1.5" stroke-dasharray="3 3"/>')
        for i, (x, y) in enumerate(points):
            d.add(f'<circle cx="{cx + x:.1f}" cy="{209 + y:.1f}" r="6" fill="{d.c[topics[i // 4][0]]}"/>')
    d.arrow("M684 209H706")
    x = 250
    for color, name, _ in topics:
        d.add(f'<circle cx="{x}" cy="381" r="6" fill="{d.c[color]}"/>')
        d.text(x + 14, 386, name, 14, "muted")
        x += 120
    d.add(f'<circle cx="{x}" cy="381" r="8" fill="none" stroke="{d.c["muted"]}" stroke-width="1.5" stroke-dasharray="3 3"/>')
    d.text(x + 16, 386, "where the main model put it", 14, "muted")
    return d


def mark(colors):
    """A broken line, and the bridge over the gap."""
    d = Drawing(64, 64, "SteadyVec", colors)
    d.add(f'<path d="M4 44H18M46 44H60" stroke="{d.c["muted"]}" stroke-width="7" stroke-linecap="round"/>')
    d.add(f'<path d="M18 44C22 12 42 12 46 44" fill="none" stroke="{d.c["ours_line"]}" stroke-width="7" stroke-linecap="round"/>')
    return d


if __name__ == "__main__":
    for draw in (outage, flow, translation, mark):
        for theme, palette in (("light", LIGHT), ("dark", DARK)):
            draw(palette).save(f"{draw.__name__}-{theme}.svg")
