<?php
// Простые SVG-графики без внешних библиотек: страница работает и без интернета.
// Подсказки при наведении - через <title>, браузер показывает их сам.

const CLASS_COLORS = ['негатив' => '#d9534f', 'нейтрально' => '#8e8e8e', 'позитив' => '#4fa84f'];

function e($s) {
    return htmlspecialchars((string)$s, ENT_QUOTES, 'UTF-8');
}

// mbstring в Windows-сборке PHP по умолчанию выключен, поэтому длину UTF-8 строки считаем сами
function ulen(string $s): int {
    return preg_match_all('/./u', $s);
}

function usub(string $s, int $n): string {
    preg_match('/^.{0,' . $n . '}/u', $s, $m);
    return $m[0];
}

function num($n, $dec = 0) {
    return number_format($n, $dec, ',', ' ');
}

// горизонтальные столбики: $rows = [[подпись, значение], ...]
function bar_h(array $rows, string $color, string $title, int $dec = 0): string {
    $max = max(array_map(fn($r) => $r[1], $rows));
    $rowH = 30; $labelW = 170; $barW = 150; $w = $labelW + $barW + 70;
    $h = 40 + count($rows) * $rowH;
    $svg = "<svg viewBox='0 0 $w $h' class='chart' role='img' aria-label='" . e($title) . "'>";
    $svg .= "<text x='0' y='22' class='ctitle'>" . e($title) . "</text>";
    foreach ($rows as $i => [$label, $v]) {
        $y = 40 + $i * $rowH;
        $bw = max(2, $v / $max * $barW);
        $svg .= "<g><title>" . e($label) . ": " . num($v, $dec) . "</title>";
        $svg .= "<text x='" . ($labelW - 10) . "' y='" . ($y + 21) . "' text-anchor='end' class='lbl'>" . e($label) . "</text>";
        $svg .= "<rect x='$labelW' y='" . ($y + 4) . "' width='$bw' height='" . ($rowH - 10) . "' rx='3' fill='$color'/>";
        $svg .= "<text x='" . ($labelW + $bw + 8) . "' y='" . ($y + 21) . "' class='val'>" . num($v, $dec) . "</text></g>";
    }
    return $svg . "</svg>";
}

// сгруппированные столбцы: $groups = подписи по оси x, $series = [имя => [значения]]
function columns(array $groups, array $series, string $title): string {
    $w = 620; $h = 360; $left = 70; $bottom = 300; $top = 50;
    $max = 0;
    foreach ($series as $vals) $max = max($max, max($vals));
    $max = ceil($max / 2000) * 2000;
    $svg = "<svg viewBox='0 0 $w $h' class='chart' role='img' aria-label='" . e($title) . "'>";
    $svg .= "<text x='0' y='24' class='ctitle'>" . e($title) . "</text>";
    for ($t = 0; $t <= $max; $t += 4000) {
        $y = $bottom - $t / $max * ($bottom - $top);
        $svg .= "<line x1='$left' x2='$w' y1='$y' y2='$y' class='grid'/><text x='" . ($left - 8) . "' y='" . ($y + 5) . "' text-anchor='end' class='axis'>" . num($t) . "</text>";
    }
    $gw = ($w - $left) / count($groups); $n = count($series); $bw = $gw * 0.75 / $n;
    foreach ($groups as $gi => $g) {
        $x0 = $left + $gi * $gw + $gw * 0.125;
        $si = 0;
        foreach ($series as $name => $vals) {
            $v = $vals[$gi]; $bh = $v / $max * ($bottom - $top);
            $svg .= "<rect x='" . ($x0 + $si * $bw) . "' y='" . ($bottom - $bh) . "' width='" . ($bw - 3) . "' height='$bh' fill='" . CLASS_COLORS[$name] . "'><title>" . e("$g, $name: " . num($v)) . "</title></rect>";
            $si++;
        }
        $svg .= "<text x='" . ($x0 + $gw * 0.375) . "' y='" . ($bottom + 28) . "' text-anchor='middle' class='lbl'>" . e($g) . "</text>";
    }
    return $svg . legend(array_keys($series), $left, $h - 12) . "</svg>";
}

// линии: $xs - подписи по x, $series = [имя => [значения]], $colors = [имя => цвет]
function lines(array $xs, array $series, string $title, array $colors, string $fmt = 'pct', ?float $ymin = null, ?float $ymax = null, bool $labels = false): string {
    $w = 620; $h = 360; $left = 70; $right = 20; $bottom = 290; $top = 50;
    $all = array_merge(...array_values($series));
    $lo = $ymin ?? 0; $hi = $ymax ?? max($all) * 1.1;
    $fx = fn($i) => $left + $i * ($w - $left - $right) / max(1, count($xs) - 1);
    $fy = fn($v) => $bottom - ($v - $lo) / ($hi - $lo) * ($bottom - $top);
    $fv = fn($v) => $fmt === 'pct' ? round($v * 100) . '%' : number_format($v, 3, ',', '');
    $svg = "<svg viewBox='0 0 $w $h' class='chart' role='img' aria-label='" . e($title) . "'>";
    $svg .= "<text x='0' y='24' class='ctitle'>" . e($title) . "</text>";
    for ($k = 0; $k <= 4; $k++) {
        $v = $lo + ($hi - $lo) * $k / 4; $y = $fy($v);
        $svg .= "<line x1='$left' x2='" . ($w - $right) . "' y1='$y' y2='$y' class='grid'/><text x='" . ($left - 8) . "' y='" . ($y + 5) . "' text-anchor='end' class='axis'>" . $fv($v) . "</text>";
    }
    $step = count($xs) > 8 ? 2 : 1;
    foreach ($xs as $i => $x) {
        if ($i % $step === 0) $svg .= "<text x='" . $fx($i) . "' y='" . ($bottom + 26) . "' text-anchor='middle' class='axis'>" . e($x) . "</text>";
    }
    foreach ($series as $name => $vals) {
        $pts = [];
        foreach ($vals as $i => $v) $pts[] = $fx($i) . ',' . $fy($v);
        $c = $colors[$name];
        $svg .= "<polyline points='" . implode(' ', $pts) . "' fill='none' stroke='$c' stroke-width='3'/>";
        foreach ($vals as $i => $v) {
            $svg .= "<circle cx='" . $fx($i) . "' cy='" . $fy($v) . "' r='5' fill='$c'><title>" . e("$name, {$xs[$i]}: " . $fv($v)) . "</title></circle>";
            if ($labels) $svg .= "<text x='" . $fx($i) . "' y='" . ($fy($v) - 12) . "' text-anchor='middle' class='val'>" . $fv($v) . "</text>";
        }
    }
    if (count($series) > 1) $svg .= legend(array_keys($series), $left, $h - 12, $colors);
    return $svg . "</svg>";
}

function legend(array $names, $x, $y, ?array $colors = null): string {
    $out = '';
    foreach ($names as $name) {
        $c = $colors[$name] ?? CLASS_COLORS[$name];
        $out .= "<rect x='$x' y='" . ($y - 14) . "' width='16' height='16' rx='3' fill='$c'/><text x='" . ($x + 22) . "' y='$y' class='lbl'>" . e($name) . "</text>";
        $x += 40 + ulen($name) * 11;
    }
    return $out;
}

// матрица ошибок: доли по строкам, в подсказке - число отзывов
function confusion(array $share, array $count, string $title, string $sub): string {
    $names = ['негатив', 'нейтрально', 'позитив'];
    $cell = 96; $left = 130; $top = 92; $w = $left + 3 * $cell + 10; $h = $top + 3 * $cell + 10;
    $svg = "<svg viewBox='0 0 $w $h' class='chart cm' role='img' aria-label='" . e($title) . "'>";
    $svg .= "<text x='0' y='24' class='ctitle'>" . e($title) . "</text><text x='0' y='48' class='axis'>" . e($sub) . "</text>";
    foreach ($names as $j => $n) {
        $svg .= "<text x='" . ($left + $j * $cell + $cell / 2) . "' y='" . ($top - 10) . "' text-anchor='middle' class='lbl'>" . e(["негат.", "нейтр.", "позит."][$j]) . "</text>";
    }
    foreach ($share as $i => $row) {
        $svg .= "<text x='" . ($left - 10) . "' y='" . ($top + $i * $cell + $cell / 2 + 6) . "' text-anchor='end' class='lbl' fill='" . CLASS_COLORS[$names[$i]] . "'>" . e($names[$i]) . "</text>";
        foreach ($row as $j => $v) {
            $a = min(1, $v / 0.9);
            $fill = sprintf('rgb(%d,%d,%d)', 255 - (255 - 46) * $a, 255 - (255 - 109) * $a, 255 - (255 - 164) * $a);
            $txt = $v > 0.45 ? '#fff' : '#1f2430';
            $x = $left + $j * $cell; $y = $top + $i * $cell;
            $svg .= "<g><title>" . e("на самом деле {$names[$i]}, модель: {$names[$j]} — " . num($count[$i][$j]) . " отзывов") . "</title>";
            $svg .= "<rect x='$x' y='$y' width='" . ($cell - 2) . "' height='" . ($cell - 2) . "' fill='$fill'/>";
            $svg .= "<text x='" . ($x + $cell / 2) . "' y='" . ($y + $cell / 2 + 9) . "' text-anchor='middle' class='cmval' fill='$txt'>" . round($v * 100) . "%</text></g>";
        }
    }
    return $svg . "</svg>";
}
