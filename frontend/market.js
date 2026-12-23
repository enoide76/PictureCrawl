// Market finds: scan, list, price history and review marks

const RUN_STATUS = {
    completed: 'Abgeschlossen',
    partial: 'Teilweise abgeschlossen',
    failed: 'Abruf fehlgeschlagen',
    running: 'Läuft oder abgebrochen'
};
const PRICE_TYPES = {
    asking: 'Angebotspreis',
    auction_unspecified: 'Auktionspreis, Art ungeklärt',
    unknown: 'Preisart ungeklärt'
};
const ORIGINS = { demo: 'Beispieldaten', live: 'Automatischer Abruf', unknown: 'Herkunft ungeklärt' };

const $ = id => document.getElementById(id);

$('scanForm').addEventListener('submit', startScan);
$('filterForm').addEventListener('submit', event => event.preventDefault());
$('filterForm').addEventListener('change', loadItems);

init();

async function init() {
    try {
        const status = await api('/api/status');
        const banner = $('modeBanner');
        banner.hidden = false;
        banner.textContent = status.mode === 'demo'
            ? 'Demobetrieb: Alle Angebote sind mitgelieferte Beispieldaten. Es wird kein Marktplatz abgerufen.'
            : 'Echter Betrieb: Es ist noch keine Quelle angeschlossen.';
        if (!status.monitoring_enabled) {
            banner.textContent += ' Die Marktbeobachtung ist abgeschaltet.';
        }
        for (const source of status.sources) {
            $('scanSource').append(el('option', { value: source }, source));
            $('filterSource').append(el('option', { value: source }, source));
        }
        for (const [name, label] of Object.entries(status.scenarios)) {
            $('scanScenario').append(el('option', { value: name }, label));
        }
        $('scenarioField').hidden = Object.keys(status.scenarios).length === 0;
        await refresh();
    } catch (error) {
        showScanMessage(error.message, 'error');
    }
}

function refresh() {
    return Promise.all([loadItems(), loadRuns()]);
}

function showScanMessage(text, kind) {
    $('scanResult').replaceChildren(el('p', { class: `message ${kind}` }, text));
}

function newRunKey() {
    return Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
}

async function startScan(event) {
    event.preventDefault();
    const button = $('scanButton');
    button.disabled = true;

    const params = new URLSearchParams({
        scenario: $('scanScenario').value || 'standard',
        run_key: newRunKey()
    });
    if ($('scanSource').value) params.append('sources', $('scanSource').value);

    try {
        showScanResult(await api(`/api/monitoring/run-scan?${params}`, { method: 'POST' }));
    } catch (error) {
        if (error.data && error.data.runs) {
            showScanResult(error.data);
        } else {
            showScanMessage(error.message, 'error');
        }
    } finally {
        button.disabled = false;
    }
    await refresh().catch(error => showScanMessage(error.message, 'error'));
}

function showScanResult(result) {
    const counts = `${result.items_scanned} gelesen, ${result.items_new} neu, ${result.items_changed} geändert, ` +
        `${result.items_unchanged} unverändert, ${result.items_failed} fehlerhaft`;
    const text = [`${RUN_STATUS[result.status]}: ${counts}.`];
    if (result.error) {
        text.push(`${result.error}. Bekannte Angebote bleiben unverändert, ein Verkauf lässt sich daraus nicht ableiten.`);
    }
    showScanMessage(text.join(' '), result.status === 'completed' ? 'ok' : 'error');
}

async function loadItems() {
    const params = new URLSearchParams();
    if ($('filterSource').value) params.set('source', $('filterSource').value);
    if ($('filterMarked').checked) params.set('marked', 'true');

    let data;
    try {
        data = await api(`/api/market/items?${params}`);
    } catch (error) {
        $('items').replaceChildren(el('p', { class: 'message error' }, error.message));
        return;
    }
    $('itemCount').textContent = data.items.length < data.total
        ? `(${data.items.length} von ${data.total})` : `(${data.total})`;
    $('items').replaceChildren(...data.items.map(renderItem));
    if (data.total === 0) {
        $('items').append(el('p', { class: 'message' },
            $('filterMarked').checked ? 'Kein Angebot ist vorgemerkt.' : 'Noch keine Angebote. Starte einen Suchlauf.'));
    }
}

async function loadRuns() {
    const runs = await api('/api/monitoring/runs');
    $('runs').replaceChildren(...runs.map(run => el('tr', {},
        el('td', {}, dateTime(run.started_at)),
        el('td', {}, run.source),
        el('td', { class: run.status === 'completed' ? '' : 'problem' }, run.error || RUN_STATUS[run.status]),
        ...[run.items_read, run.items_new, run.items_changed, run.items_unchanged, run.items_failed]
            .map(count => el('td', {}, String(count)))
    )));
}

function renderPicture(item) {
    const note = text => el('span', {}, text);
    // The sample addresses lead nowhere, so they are not requested
    if (item.data_origin === 'demo') return el('div', { class: 'picture' }, note('Kein Bild in den Beispieldaten'));

    const url = webUrl(item.image_urls[0]);
    const box = el('div', { class: 'picture' });
    box.append(url
        ? el('img', {
            src: url, alt: '', loading: 'lazy', referrerpolicy: 'no-referrer',
            onerror: () => box.replaceChildren(note('Bild nicht abrufbar'))
        })
        : note('Kein Bild'));
    return box;
}

function renderItem(item) {
    const link = webUrl(item.url);
    const change = item.price_change;
    const marked = item.review && item.review.status === 'open';
    const signed = value => (value > 0 ? '+' : '') + value;

    return el('article', { class: `item${marked ? ' marked' : ''}`, 'data-item': item.external_id || item.id },
        renderPicture(item),
        el('div', { class: 'item-body' },
            el('h3', {}, item.title),
            el('p', { class: 'meta' },
                [item.source, item.location, ORIGINS[item.data_origin]].filter(Boolean).join(' · ')),
            item.description ? el('p', {}, item.description) : null,
            el('p', { class: 'meta' },
                `Werkart ungeprüft. ${item.is_artwork ? 'Von der Quelle als Kunstwerk geführt.' : 'Von der Quelle nicht als Kunstwerk geführt.'} ` +
                `Bildadressen: ${item.image_urls.length}. Zuletzt gesehen: ${dateTime(item.last_seen_at)}.`),
            link
                ? el('p', {}, el('a', { href: link, target: '_blank', rel: 'noopener noreferrer' }, 'Zum Originalangebot'))
                : el('p', { class: 'meta' }, 'Kein gültiger Quellenlink'),
            el('details', { ontoggle: event => loadHistory(event.currentTarget, item.id) },
                el('summary', {}, 'Preisverlauf'), el('div', {})),
            renderReview(item, marked)
        ),
        el('div', { class: 'item-price' },
            el('strong', {}, money(item.price, item.currency)),
            el('span', { class: 'meta' }, PRICE_TYPES[item.price_type]),
            change ? el('span', { class: 'change' },
                `${change.difference > 0 ? '+' : ''}${money(change.difference, change.currency)}` +
                (change.percent === null ? '' : ` (${signed(change.percent).replace('.', ',')} %)`)) : null,
            renderValue(item.market_value)
        )
    );
}

function renderValue(value) {
    if (value.status === 'open') {
        return el('span', { class: 'value-open', title: value.rationale }, 'Marktwert offen');
    }
    return el('span', { class: 'meta' }, `Geschätzt ${money(value.min)} bis ${money(value.max)}`);
}

async function loadHistory(details, itemId) {
    if (!details.open) return;
    const target = details.lastElementChild;
    try {
        const item = await api(`/api/market/items/${itemId}`);
        target.replaceChildren(el('ul', { class: 'history' }, ...item.price_history.map(point =>
            el('li', {},
                el('strong', {}, money(point.price, point.currency)),
                ` seit ${dateTime(point.observed_at)}` +
                (point.observations > 1 ? `, ${point.observations}-mal gesehen, zuletzt ${dateTime(point.last_observed_at)}` : ''))
        )));
    } catch (error) {
        target.replaceChildren(el('p', { class: 'message error' }, error.message));
    }
}

function renderReview(item, marked) {
    const review = item.review || {};
    const note = el('textarea', { rows: 2, placeholder: 'z. B. Rückseite, Signatur, Technik und Maße ohne Rahmen prüfen' });
    note.value = review.note || '';
    const due = el('input', { type: 'date', value: review.due_date });
    const message = el('p', { class: 'message error', hidden: true });

    const save = async status => {
        try {
            await api(`/api/market/items/${item.id}/review`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ status, note: note.value, due_date: due.value || null })
            });
            await loadItems();
        } catch (error) {
            message.hidden = false;
            message.textContent = error.message;
        }
    };

    const dueText = review.due_date ? ` bis ${new Date(`${review.due_date}T00:00`).toLocaleDateString('de-AT')}` : '';
    return el('details', { class: 'review' },
        el('summary', {}, marked ? `Zur Prüfung vorgemerkt${dueText}${review.note ? `: ${review.note}` : ''}` : 'Zur Prüfung vormerken'),
        el('label', {}, 'Was ist zu prüfen?', note),
        el('label', {}, 'Wiedervorlage am (optional)', due),
        el('div', { class: 'toolbar' },
            el('button', { type: 'button', class: 'btn-primary', onclick: () => save('open') }, marked ? 'Änderung speichern' : 'Vormerken'),
            marked ? el('button', { type: 'button', class: 'btn-secondary', onclick: () => save('closed') }, 'Vormerkung abschließen') : null
        ),
        message
    );
}
