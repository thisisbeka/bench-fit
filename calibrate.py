"""Fit reference values to sensor readings, with a robust cross-check."""
import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median


@dataclass(frozen=True)
class Reading:
    raw: float
    reference: float


@dataclass(frozen=True)
class Line:
    slope: float
    offset: float

    def predict(self, x):
        return self.slope * x + self.offset


@dataclass(frozen=True)
class Diagnostic:
    sample: int
    raw: float
    reference: float
    estimate: float
    residual: float
    robust_residual: float
    leverage: float
    flagged: bool


@dataclass
class Result:
    ols: Line
    theil_sen: Line
    r_squared: float
    rmse: float
    residual_std: float
    slope_se: float
    robust_scale: float
    threshold: float
    rows: list[Diagnostic]

    def estimate(self, x):
        if not abs(x) <= 1e9:
            raise ValueError("контрольное показание по модулю до 10⁹")
        raw = [r.raw for r in self.rows]
        return {"raw": x, "value": self.ols.predict(x),
                "extrapolated": not min(raw) <= x <= max(raw)}


def read_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["raw", "reference"]:
            raise ValueError("ожидается шапка raw,reference")
        points = []
        for line, row in enumerate(rows, 2):
            if not row:
                continue
            if len(row) != 2 or len(points) >= 1000:
                raise ValueError(f"строка {line}: два поля, до 1000 отсчётов")
            points.append(Reading(*map(float, row)))
    return points


def robust_line(points):
    # Repeated input levels contribute to comparisons with other levels only.
    slopes = [(b.reference - a.reference) / (b.raw - a.raw)
              for i, a in enumerate(points) for b in points[i+1:] if b.raw != a.raw]
    if any(not math.isfinite(k) for k in slopes):
        raise ValueError("слишком малое расстояние между уровнями показаний")
    k = median(slopes)
    b = median(p.reference - k*p.raw for p in points)
    if not math.isfinite(b) or not math.isfinite(k) or abs(k) > 1e24:
        raise ValueError("проверьте масштаб исходных данных")
    return Line(k, b)


def calibrate(points, threshold=3.5, noise_floor=0.0):
    if not 4 <= len(points) <= 1000:
        raise ValueError("нужно от 4 до 1000 пар")
    if not 0 < threshold <= 100 or not 0 <= noise_floor <= 1e9:
        raise ValueError("порог от 0 (исключая) до 100, уровень шума от 0 до 10⁹")
    xs = [p.raw for p in points]
    ys = [p.reference for p in points]
    if any(not abs(v) <= 1e9 for v in xs + ys):
        raise ValueError("нужны конечные числа по модулю до 10⁹")
    if len(set(xs)) < 3 or max(xs) - min(xs) < 1e-10 or max(ys) - min(ys) < 1e-10:
        raise ValueError("нужны три разных уровня датчика и ненулевой диапазон эталона")
    n = len(points)
    xmean, ymean = fmean(xs), fmean(ys)
    sxx = math.fsum((x-xmean)**2 for x in xs)
    syy = math.fsum((y-ymean)**2 for y in ys)
    sxy = math.fsum((p.raw-xmean) * (p.reference-ymean) for p in points)
    slope = sxy / sxx
    line = Line(slope, ymean - slope * xmean)
    robust = robust_line(points)
    deviations = [p.reference - robust.predict(p.raw) for p in points]
    center = median(deviations)
    mad = median(abs(d-center) for d in deviations)
    # Avoid flagging insignificant roundoff for an exactly straight calibration.
    numeric_floor = 64 * math.ulp(max(1.0, max(map(abs, ys)), abs(robust.offset)))
    scale = max(1.4826 * mad, noise_floor, numeric_floor)
    rows = []
    for i, (p, deviation) in enumerate(zip(points, deviations), 1):
        prediction = line.predict(p.raw)
        leverage = 1/n + (p.raw-xmean)**2 / sxx
        flagged = abs(deviation - center) > threshold * scale
        rows.append(Diagnostic(i, p.raw, p.reference, prediction, p.reference - prediction,
                               deviation, leverage, flagged))
    sse = math.fsum(r.residual**2 for r in rows)
    sigma = math.sqrt(sse / (n-2))
    return Result(line, robust, 1 - sse / syy, math.sqrt(sse / n), sigma,
                  sigma / math.sqrt(sxx), scale, threshold, rows)


def draw(result):
    rows = result.rows
    xmin, xmax = min(p.raw for p in rows), max(p.raw for p in rows)
    ylim = [p.reference for p in rows] + [p.estimate for p in rows]
    ymin, ymax = min(ylim), max(ylim)
    extent = max(abs(p.residual) for p in rows) or 1.0
    count = sum(p.flagged for p in rows)

    def x(v):
        return 115 + 854*(v-xmin)/(xmax-xmin)

    def y(v):
        return 358 - 221*(v-ymin)/(ymax-ymin)

    svg = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="670" viewBox="0 0 1050 670">
<title>Линейная калибровка и остатки</title>
<rect width="1050" height="670" rx="22" fill="#f5f7f4"/>
<g font-family="sans-serif" font-size="16" fill="#172c41">
<text x="53" y="55" font-weight="bold" font-size="28">Калибровка</text>
<text x="975" y="54" font-size="19" text-anchor="end">R² = {result.r_squared:.5g}   ·   RMSE = {result.rmse:.4g}</text>
<text x="53" y="100">Эталон</text>
<circle cx="733" cy="94" r="6" fill="#c44a2c"/>
<text x="752" y="100">Проверить вручную   ·   {count}</text>
<text x="53" y="417">Остатки МНК</text>"""]
    for i in range(6):
        raw = xmin + (xmax-xmin)*i/5
        target = ymin + (ymax-ymin)*i/5
        svg.append(f'<path d="M{x(raw):.2f} 137V358M{x(raw):.2f} 465V575M115 {y(target):.2f}H969" '
                   'stroke="#d7e0dc"/>'
                   f'<text x="99" y="{y(target)+5:.2f}" text-anchor="end">{target:.4g}</text>'
                   f'<text x="{x(raw):.2f}" y="609" text-anchor="middle">{raw:.4g}</text>')
    for i in (-1, 0, 1):
        py = 520 - 55*i
        svg.append(f'<path d="M115 {py}H969" stroke="#99b4b2"/>'
                   f'<text x="99" y="{py+5}" text-anchor="end">{extent*i:.3g}</text>')
    svg.append(f'<path d="M115 {y(result.ols.predict(xmin)):.2f}L969 {y(result.ols.predict(xmax)):.2f}" '
               'stroke="#28758a" stroke-width="3"/>')
    for p in rows:
        color = "#c44a2c" if p.flagged else "#194974"
        px, py = x(p.raw), y(p.reference)
        ry = 520 - 55 * p.residual / extent
        svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="6" stroke="white" fill="{color}"/>'
                   f'<path d="M{px:.2f} 520V{ry:.2f}" stroke="{color}" stroke-width="2"/>'
                   f'<circle cx="{px:.2f}" cy="{ry:.2f}" r="5" fill="{color}"/>')
    svg.append('<text x="542" y="648" text-anchor="middle">Показание датчика</text></g></svg>')
    return "\n".join(svg)


def export_csv(rows, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(asdict(rows[0])), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: f"{v:.10g}" if isinstance(v, float) else v
                          for k, v in asdict(row).items()})


def main():
    parser = argparse.ArgumentParser(description="Линейная калибровка показаний датчика")
    parser.add_argument("input", type=Path)
    parser.add_argument("--predict", type=float, nargs="+", default=[], help="контрольные показания")
    parser.add_argument("--threshold", type=float, default=3.5, help="порог подозрительных отсчётов")
    parser.add_argument("--noise-floor", type=float, default=0.0, help="минимум масштаба в единицах эталона")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    try:
        paths = [p.resolve() for p in (args.input, args.svg, args.json, args.csv) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("задайте разные файлы")
        fit = calibrate(read_pairs(args.input), args.threshold, args.noise_floor)
        estimates = [fit.estimate(x) for x in args.predict]
        print(f"МНК   y = {fit.ols.slope:.8g} x {fit.ols.offset:+.8g}")
        print(f"R² {fit.r_squared:.6f} · RMSE {fit.rmse:.5g} · ошибка наклона {fit.slope_se:.5g}")
        flagged = [str(r.sample) for r in fit.rows if r.flagged]
        print("Проверить отсчёты:", ", ".join(flagged) if flagged else "нет отметок")
        for e in estimates:
            suffix = " · экстраполяция" if e["extrapolated"] else ""
            print(f"{e['raw']:g} → {e['value']:.6g}{suffix}")
        if args.svg:
            args.svg.write_text(draw(fit), encoding="utf-8")
        if args.json:
            report = dict(asdict(fit), estimates=estimates)
            args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.csv:
            export_csv(fit.rows, args.csv)
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
