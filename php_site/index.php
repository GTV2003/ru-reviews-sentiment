<?php
// Презентация проекта на PHP. Запуск из корня проекта:
//   php -S localhost:8080 -t php_site
// Данные для графиков - php_site/data.json (делает php_site/export_data.py),
// предсказания для демо - predict.py (вызываем Python, модели обучены в sklearn/PyTorch).
require __DIR__ . '/charts.php';

$D = json_decode(file_get_contents(__DIR__ . '/data.json'), true);
$CLS = ['негатив', 'нейтрально', 'позитив'];
$NAMES = ['svm' => 'TF-IDF + SVM', 'logreg' => 'TF-IDF + LogReg', 'lstm' => 'BiLSTM'];
$PAGES = ['Задача и данные', 'Разведочный анализ', 'Модели', 'Результаты', 'Разбор ошибок', 'Попробовать самому', 'Выводы'];
$p = max(1, min(count($PAGES), (int)($_GET['p'] ?? 1)));

function dot($cls) {
    return "<span class='dot' style='background:" . CLASS_COLORS[$cls] . "'></span>";
}

// вызываем predict.py: текст на stdin, JSON на stdout
function predict(string $text): ?array {
    $root = dirname(__DIR__);
    $python = getenv('PYTHON') ?: 'python';
    $env = array_merge(getenv(), ['PYTHONIOENCODING' => 'utf-8', 'PYTHONWARNINGS' => 'ignore']);
    $proc = proc_open([$python, $root . '/predict.py'], [0 => ['pipe', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, $root, $env);
    if (!is_resource($proc)) return null;
    fwrite($pipes[0], $text);
    fclose($pipes[0]);
    $out = stream_get_contents($pipes[1]);
    stream_get_contents($pipes[2]);
    fclose($pipes[1]);
    fclose($pipes[2]);
    proc_close($proc);
    return json_decode($out, true);
}

$metrics = [];
foreach ($D['metrics'] as $m) $metrics[$m['model']] = $m;
?>
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title><?= e($PAGES[$p - 1]) ?> · Тональность отзывов</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<nav class="side">
  <div class="brand">Тональность отзывов</div>
  <ol>
  <?php foreach ($PAGES as $i => $name): ?>
    <li><a href="?p=<?= $i + 1 ?>" class="<?= $i + 1 === $p ? 'active' : '' ?>"><?= e($name) ?></a></li>
  <?php endforeach; ?>
  </ol>
  <div class="hint">← → — листать слайды</div>
</nav>
<main>
<?php if ($p === 1): ?>
  <h1>Классификация русскоязычных отзывов на три класса тональности</h1>
  <p class="authors">Габараев Владимир, Глухарев Тихон, Головачев Егор, Кобелев Иван, Овсяник Геннадий</p>
  <hr>
  <p><b>Задача:</b> по тексту отзыва определить тональность — негатив, нейтрально или позитив.
     Пригодится для мониторинга отзывов на маркетплейсе и поиска проблемных товаров и продавцов.</p>
  <p><b>Датасет:</b> <a href="https://huggingface.co/datasets/ImpulseLeap/ru-comments-classification">ImpulseLeap/ru-comments-classification</a>
     — отзывы покупателей на одежду. <b>Маркетплейс — судя по текстам, AliExpress:</b> в карточке датасета источник не указан,
     но «Али» / «Алиэкспресс» упоминается в <?= num($D['mentions']['AliExpress («Али», «Алиэкспресс»)']) ?> отзывах,
     «спор» с продавцом — в <?= num($D['mentions']['«спор» с продавцом']) ?>, а Wildberries и Ozon — ни разу.</p>
  <div class="stats">
    <?php foreach (['train' => 'обучаем', 'val' => 'подбираем параметры', 'test' => 'итоговая оценка'] as $k => $why): ?>
      <div class="card stat"><div class="big"><?= num($D['sizes'][$k]) ?></div><div><b><?= $k ?></b> — <?= $why ?></div></div>
    <?php endforeach; ?>
  </div>
  <p class="note">Убрали пустые тексты, 856 дубликатов и 123 отзыва, которые повторялись в test.</p>
  <h2>Как выглядят отзывы</h2>
  <?php
  $examples = [
      'негатив' => ['Очень плохо, посылка не пришла, вернули не всю сумму денег, не советую!',
                    'блузка пришла вообще другого размера,не того которого заказывала. в итоге очень велика. зря потратила деньги!'],
      'нейтрально' => ['качество не очень. на картинке красиво. так не очень',
                       'цвет отличается намного бледнее чем на картинке, материал очень тонкий синтетика'],
      'позитив' => ['платье очень хорошее.качественное.Спасибо продавцу.',
                    'очень красивый тёплый и приятный свитер. доставка быстрая )))'],
  ];
  ?>
  <div class="cols3">
    <?php foreach ($examples as $cls => $texts): ?>
      <div><h3><?= dot($cls) . e($cls) ?></h3>
        <?php foreach ($texts as $t): ?><blockquote><?= e($t) ?></blockquote><?php endforeach; ?>
      </div>
    <?php endforeach; ?>
  </div>
  <p>Нейтральный — это не «без эмоций», а скорее «3 звезды»: товар так себе, но без катастрофы.</p>

<?php elseif ($p === 2): ?>
  <h1>Разведочный анализ</h1>
  <div class="cols2">
    <div><?= columns(['train', 'val', 'test'], array_combine($CLS, array_map(fn($i) => array_map(fn($s) => $D['counts'][$s][$i], ['train', 'val', 'test']), [0, 1, 2])), 'Количество отзывов по классам') ?>
      <p>Классы <b>сбалансированы</b>, основная метрика — macro-F1.</p></div>
    <div><?= lines(array_map(fn($b) => (string)$b, $D['length_bins']), array_combine($CLS, array_map(fn($c) => $D['lengths'][$c], $CLS)), 'Длина отзыва в словах (доля отзывов класса)', CLASS_COLORS) ?>
      <p>Отзывы короткие (медиана <?= $D['medians']['позитив'] ?>–<?= $D['medians']['негатив'] ?> слов), <b>негативные длиннее</b>.</p></div>
  </div>
  <h2>Самые частые слова (леммы, без стоп-слов)</h2>
  <div class="cols3">
    <?php foreach ($CLS as $c): ?><div><?= bar_h($D['top_words'][$c], CLASS_COLORS[$c], $c) ?></div><?php endforeach; ?>
  </div>
  <ul>
    <li><b>«не»</b> в негативе встречается в 3 раза чаще, чем в позитиве, поэтому мы не удаляем его вместе со стоп-словами</li>
    <li>негатив — про недоставку и возврат денег (<i>продавец, деньги, вернуть, спор</i>), нейтральное — про размер (<i>размер, но</i>)</li>
    <li>смайлы <code>)))</code> и <code>(((</code> тоже несут тональность — заменяем их на токены, а не выкидываем</li>
  </ul>

<?php elseif ($p === 3): ?>
  <h1>Модели</h1>
  <div class="cols2">
    <div class="card"><h2>Простой NLP: TF-IDF + SVM / LogReg</h2><ul>
      <li>лемматизация (pymorphy3), стоп-слова убираем, но <b>«не», «но», «без» оставляем</b></li>
      <li><b>TF-IDF</b> по словам и парам слов — пары ловят «не подойти», «не соответствовать»</li>
      <li>параметр <b>C</b> подобрали по val: 0.1 для SVM, 1 для LogReg</li></ul></div>
    <div class="card"><h2>Продвинутый NLP: BiLSTM</h2><ul>
      <li>на вход — слова как есть, эмбеддинги 128 учатся с нуля</li>
      <li>двунаправленный LSTM (2 × 128) → mean + max pooling → 3 класса</li>
      <li><b>ранняя остановка</b> по macro-F1 на val</li></ul></div>
  </div>
  <?php $h = $D['lstm_history']; $ep = array_map('strval', $h['epoch']); ?>
  <div class="cols2">
    <div><?= lines($ep, ['train' => $h['train_loss'], 'val' => $h['val_loss']], 'Ошибка (loss) по эпохам', ['train' => '#2e6da4', 'val' => '#e0a030'], 'num', 0.4, 0.8) ?></div>
    <div><?= lines($ep, ['macro-F1 на val' => $h['val_f1']], 'macro-F1 на val', ['macro-F1 на val' => '#4fa84f'], 'num', 0.70, 0.76, true) ?></div>
  </div>
  <p>Уже после 2-й эпохи качество на val падает — модель переобучается, берём веса 2-й эпохи.</p>

<?php elseif ($p === 4): ?>
  <h1>Результаты на test (5 000 отзывов)</h1>
  <?php
  $cols = ['accuracy' => fn($m) => $m['accuracy'], 'macro-F1' => fn($m) => $m['macro_f1']];
  foreach ($CLS as $c) $cols["F1 $c"] = fn($m) => $m['f1_per_class'][$c];
  ?>
  <table class="metrics">
    <tr><th>модель</th><?php foreach ($cols as $name => $f): ?><th><?= e($name) ?></th><?php endforeach; ?><th>обучение, с</th></tr>
    <?php foreach ($metrics as $key => $m): ?>
      <tr><td><?= e($NAMES[$key]) ?></td>
      <?php foreach ($cols as $f): $best = max(array_map($f, $metrics)); ?>
        <td class="<?= $f($m) == $best ? 'best' : '' ?>"><?= number_format($f($m), 3) ?></td>
      <?php endforeach; ?>
      <td><?= round($m['train_time_sec']) ?></td></tr>
    <?php endforeach; ?>
  </table>
  <p><b>Все три модели ≈ 0.75 macro-F1</b>, разница меньше 0.01. LSTM учится примерно в 80 раз дольше SVM, но не выигрывает.</p>
  <h2>Матрицы ошибок</h2>
  <p class="note">Доля от отзывов каждого класса; наведите на клетку, чтобы увидеть число отзывов.</p>
  <div class="cols3">
    <?php foreach ($NAMES as $key => $name): ?>
      <div><?= confusion($D['confusion'][$key]['share'], $D['confusion'][$key]['count'], $name, 'macro-F1 = ' . number_format($metrics[$key]['macro_f1'], 3)) ?></div>
    <?php endforeach; ?>
  </div>
  <p>Позитив узнают хорошо (F1 ≈ 0.87). Ошибки — <b>на границе с нейтральным классом</b>, негатив с позитивом путаются редко.</p>
  <h2>Самые важные слова (логистическая регрессия)</h2>
  <div class="cols3">
    <?php foreach ($CLS as $c): ?><div><?= bar_h($D['logreg_words'][$c], CLASS_COLORS[$c], $c, 1) ?></div><?php endforeach; ?>
  </div>
  <ul>
    <li>пары слов сработали: <i>не вернуть, не соответствовать, не рекомендовать</i> — сильные признаки негатива</li>
    <li>у нейтрального класса есть <b>«три звезды»</b> — нейтральные отзывы, похоже, это оценки на 3 звезды</li>
  </ul>

<?php elseif ($p === 5): ?>
  <h1>Разбор ошибок</h1>
  <p>Модели ошибаются примерно на каждом четвёртом отзыве. Типичные причины:</p>
  <ul>
    <li><b>смешанные отзывы</b> — «Шорты пришли с браком.. в остальном все отлично»: граница нейтрального класса размыта</li>
    <li><b>ирония и сравнения</b> — «на картинке начёс большой и толстый, а на деле как колготки»</li>
    <li><b>ошибки разметки</b> — метки, судя по всему, ставили по звёздам покупателя (1–2 — негатив, 3 — нейтрально, 4–5 — позитив), а не по тексту. Три примера:</li>
  </ul>
  <div class="cols3">
    <?php foreach ($D['disputed'] as $d): ?>
      <div class="card">
        <blockquote><?= e($d['text']) ?></blockquote>
        <p><b>В датасете:</b> <?= dot($CLS[$d['label']]) . e($CLS[$d['label']]) ?></p>
        <p><?php foreach ($NAMES as $key => $name): $l = $CLS[$d['pred'][$key]['label']]; ?><?= e($name) ?>: <?= dot($l) . e($l) ?><br><?php endforeach; ?></p>
        <p class="note"><i><?= e($d['comment']) ?></i></p>
      </div>
    <?php endforeach; ?>
  </div>
  <p>Часть «ошибок» на test — на самом деле ошибки разметки. Поэтому качество и упирается примерно в 0.75.</p>

<?php elseif ($p === 6): ?>
  <h1>Попробовать самому</h1>
  <?php $text = trim($_POST['text'] ?? 'Шли долго, но платье отличное, размер подошёл'); ?>
  <form method="post" action="?p=6">
    <textarea name="text" rows="3"><?= e($text) ?></textarea>
    <button type="submit">Определить тональность</button>
  </form>
  <?php if ($_SERVER['REQUEST_METHOD'] === 'POST' && $text !== ''):
    $res = predict($text);
    if (!$res || !isset($res['svm'])): ?>
      <p class="error">Не удалось запустить predict.py. Проверьте, что Python и библиотеки из requirements.txt установлены
         (путь к Python можно задать переменной окружения PYTHON).</p>
    <?php else: ?>
      <div class="cols3">
      <?php foreach ($NAMES as $key => $name): if (!isset($res[$key])) continue; $l = $CLS[$res[$key]['label']]; ?>
        <div class="card"><b><?= e($name) ?></b>
          <div class="answer"><?= dot($l) . e($l) ?></div>
          <?php if ($res[$key]['proba']): foreach ($res[$key]['proba'] as $i => $pr): ?>
            <div class="prob"><span><?= e($CLS[$i]) ?>: <?= round($pr * 100) ?>%</span>
              <div class="track"><div style="width:<?= round($pr * 100) ?>%;background:<?= CLASS_COLORS[$CLS[$i]] ?>"></div></div></div>
          <?php endforeach; else: ?><p class="note">У LinearSVC нет вероятностей, показываем только класс.</p><?php endif; ?>
        </div>
      <?php endforeach; ?>
      </div>
    <?php endif; ?>
  <?php endif; ?>
  <p>Примеры для проверки:</p>
  <ul class="examples">
    <li><code>Пришло через два месяца, размер не тот, деньги вернули</code></li>
    <li><code>Ну просто супер, рукав порвался на второй день</code></li>
  </ul>
  <p>Второй пример — ирония: все три модели считают его позитивным.</p>

<?php elseif ($p === 7): ?>
  <h1>Выводы</h1>
  <?php $best = array_reduce($D['metrics'], fn($a, $m) => !$a || $m['macro_f1'] > $a['macro_f1'] ? $m : $a); ?>
  <div class="success">Лучшая модель: <b><?= e($NAMES[$best['model']]) ?></b>, macro-F1 = <?= number_format($best['macro_f1'], 3) ?></div>
  <ol class="concl">
    <li><b>Все три модели дают ≈ 0.75 macro-F1.</b> Простая TF-IDF + SVM обучается за секунды и не уступает LSTM, которой нужно 6 минут.</li>
    <li><b>LSTM не выиграла:</b> отзывы короткие, тональность задают отдельные слова и пары слов, а 40 тысяч примеров мало, чтобы обучить эмбеддинги с нуля.</li>
    <li><b>Сложнее всего нейтральный класс</b> (F1 ≈ 0.65): это отзывы «на 3 звезды» со смесью плюсов и минусов.</li>
    <li><b>Часть ошибок — в разметке, а не в модели</b>, поэтому качество упирается примерно в 0.75.</li>
  </ol>
  <p><b>Что можно улучшить:</b> предобученные эмбеддинги (navec, fastText) для LSTM, дообучение трансформера (rubert-tiny2), чистка разметки.</p>
<?php endif; ?>

  <footer class="pager">
    <?php if ($p > 1): ?><a id="prev" class="btn" href="?p=<?= $p - 1 ?>">← Назад</a><?php else: ?><span></span><?php endif; ?>
    <span class="counter"><?= $p ?> / <?= count($PAGES) ?></span>
    <?php if ($p < count($PAGES)): ?><a id="next" class="btn primary" href="?p=<?= $p + 1 ?>">Далее →</a><?php else: ?><span></span><?php endif; ?>
  </footer>
</main>
<script>
// стрелки на клавиатуре листают слайды (кроме случая, когда печатаем в поле)
document.addEventListener('keydown', (ev) => {
  if (ev.target.tagName === 'TEXTAREA') return;
  const link = ev.key === 'ArrowRight' ? document.getElementById('next') : ev.key === 'ArrowLeft' ? document.getElementById('prev') : null;
  if (link) location.href = link.href;
});
</script>
</body>
</html>
