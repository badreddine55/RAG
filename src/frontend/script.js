'use strict';

const API_BASE = 'http://127.0.0.1:8000';

const $ = id => document.getElementById(id);

const form = $('composer');
const question = $('question');
const topk = $('topk');
const submit = $('submit');
const placeholder = $('placeholder');

const modes = [...document.querySelectorAll('[data-mode]')];

let mode = 'answer';
let busy = false;

// Animated placeholder

const examples = [
    'What is PagedAttention?',
    'How does the KV cache work?',
    'How does vLLM schedule requests?',
    'What is continuous batching?'
];

const reduced = matchMedia(
    '(prefers-reduced-motion: reduce)'
).matches;

let example = 0;
let length = 0;
let deleting = false;
let typed = reduced ? examples[0] : '';

function refreshInput() {
    placeholder.hidden = question.value.length > 0;

    placeholder.textContent =
        document.activeElement === question
            ? 'Ask anything about the vLLM codebase...'
            : typed;

    if (
        !placeholder.hidden &&
        document.activeElement !== question &&
        !reduced
    ) {
        const caret = document.createElement('i');

        caret.className = 'ppc-caret';
        placeholder.append(caret);
    }

    submit.dataset.ready = String(
        Boolean(question.value.trim()) && !busy
    );
}

function typeExample() {
    const text = examples[example];

    length = deleting
        ? Math.max(0, length - 3)
        : length + 1;

    typed = text.slice(0, length);

    refreshInput();

    let delay = deleting ? 22 : 46;

    if (!deleting && length >= text.length) {
        deleting = true;
        delay = 2200;
    } else if (deleting && length === 0) {
        deleting = false;
        example = (example + 1) % examples.length;
        delay = 380;
    }

    setTimeout(typeExample, delay);
}

refreshInput();

if (!reduced) {
    setTimeout(typeExample, 500);
}

for (const event of ['input', 'focus', 'blur']) {
    question.addEventListener(event, refreshInput);
}

// Glass effect following the mouse

form.addEventListener('pointermove', e => {
    const r = form.getBoundingClientRect();

    form.style.setProperty(
        '--mx',
        `${100 * (e.clientX - r.left) / r.width}%`
    );

    form.style.setProperty(
        '--my',
        `${100 * (e.clientY - r.top) / r.height}%`
    );
});

// Search / Answer selection

for (const button of modes) {
    button.addEventListener('click', () => {
        mode = button.dataset.mode;

        for (const b of modes) {
            b.setAttribute(
                'aria-pressed',
                String(b === button)
            );
        }
    });
}

// Keyboard shortcuts

question.addEventListener('keydown', e => {
    if (
        e.key === 'Enter' &&
        !e.shiftKey &&
        !e.isComposing
    ) {
        e.preventDefault();

        if (!busy) {
            form.requestSubmit();
        }
    }
});

// Loading state

function setBusy(value) {
    busy = value;

    form.setAttribute('aria-busy', String(value));

    for (const control of [
        question,
        topk,
        submit,
        ...modes
    ]) {
        control.disabled = value;
    }

    $('submit-label').textContent =
        value ? 'Working…' : 'Submit';

    refreshInput();
}

// Display loading or error messages

function feedback(title, message, error = false) {
    const panel = $('feedback');

    panel.hidden = false;
    panel.classList.toggle('error', error);

    panel.setAttribute(
        'role',
        error ? 'alert' : 'status'
    );

    $('spinner').hidden = error;
    $('feedback-title').textContent = title;
    $('feedback-text').textContent = message;
}

// Extract FastAPI error messages

function errorDetail(data, status) {
    const d = data && data.detail;

    if (typeof d === 'string' && d.trim()) {
        return d;
    }

    if (Array.isArray(d)) {
        return d.map(item => {
            const field = Array.isArray(item?.loc)
                ? item.loc.join('.')
                : '';

            const msg = typeof item?.msg === 'string'
                ? item.msg
                : 'Invalid input';

            return field ? `${field}: ${msg}` : msg;

        }).join('\n') || 'Invalid request.';
    }

    if (d && typeof d.message === 'string') {
        return d.message;
    }

    if (status === 503) {
        return (
            'A required file or service is unavailable. ' +
            'Verify the index and corpus.'
        );
    }

    if (status === 422) {
        return 'Check the question and top-k value.';
    }

    if (status >= 500) {
        return (
            'The RAG server could not process the request. ' +
            'Check its terminal logs.'
        );
    }

    return (
        'The server rejected the request. ' +
        'Check the API route and inputs.'
    );
}

// Validate retrieved sources

function isSource(s) {
    return (
        s &&
        typeof s.file_path === 'string' &&
        Number.isInteger(s.first_character_index) &&
        Number.isInteger(s.last_character_index)
    );
}

// Display API results

function render(data, requestedMode, text, elapsed) {
    const sources = requestedMode === 'search'
        ? data
        : data?.retrieved_sources;

    if (
        !Array.isArray(sources) ||
        !sources.every(isSource) ||
        (
            requestedMode === 'answer' &&
            typeof data?.answer !== 'string'
        )
    ) {
        throw new Error(
            'The API returned an unexpected response format. ' +
            'Check rag.py and api.py.'
        );
    }

    $('result-title').textContent =
        requestedMode === 'answer'
            ? 'Answer'
            : 'Search results';

    $('result-meta').textContent =
        `${elapsed.toFixed(2)} s · ` +
        `${sources.length} source` +
        `${sources.length === 1 ? '' : 's'}`;

    $('result-question').textContent = text;

    $('answer-panel').hidden =
        requestedMode !== 'answer';

    $('answer-text').textContent =
        requestedMode === 'answer' ? data.answer : '';

    $('sources').replaceChildren();

    $('empty-results').hidden = sources.length !== 0;

    sources.forEach((source, i) => {
        const li = document.createElement('li');

        li.className = 'source';

        const n = document.createElement('span');

        n.className = 'source-index';
        n.textContent = String(i + 1).padStart(2, '0');

        const body = document.createElement('div');

        const path = document.createElement('p');

        path.className = 'source-path';
        path.textContent = source.file_path;

        const range = document.createElement('p');

        range.className = 'source-range';

        range.textContent =
            `Characters ${source.first_character_index}` +
            `–${source.last_character_index}`;

        body.append(path, range);
        li.append(n, body);

        $('sources').append(li);
    });

    $('results').hidden = false;
}

// Submit request to FastAPI

form.addEventListener('submit', async e => {
    e.preventDefault();

    if (busy) {
        return;
    }

    const text = question.value.trim();
    const k = Number(topk.value);
    const requestedMode = mode;

    $('results').hidden = true;

    // Validate the question

    if (!text) {
        feedback(
            'Question required',
            'Enter a question before submitting.',
            true
        );

        form.dataset.nudge = 'true';

        setTimeout(() => {
            form.dataset.nudge = 'false';
        }, 500);

        question.focus();

        return;
    }

    // Validate k

    if (!Number.isInteger(k) || k <= 0) {
        feedback(
            'Invalid top-k',
            'Choose a positive integer.',
            true
        );

        return;
    }

    setBusy(true);

    const started = performance.now();

    // Display elapsed execution time

    const progress = () => {
        const elapsed =
            ((performance.now() - started) / 1000).toFixed(1);

        feedback(
            requestedMode === 'answer'
                ? 'Generating answer'
                : 'Searching the index',

            `${elapsed} s elapsed` +
            (
                requestedMode === 'answer'
                    ? ' · CPU generation may take a while.'
                    : ' · Retrieving relevant sources.'
            )
        );
    };

    progress();

    const timer = setInterval(progress, 250);

    try {
        // Build URL parameters

        const params = new URLSearchParams({
            question: text,
            k: String(k)
        });

        let response;

        // Send HTTP request

        try {
            response = await fetch(
                `${API_BASE}/${requestedMode}?${params}`,
                {
                    headers: {
                        Accept: 'application/json'
                    }
                }
            );

        } catch {
            throw new Error(
                'Cannot reach FastAPI at ' + API_BASE +
                '. Check that Uvicorn is running and that ' +
                'CORS permits this frontend.'
            );
        }

        // Parse JSON response

        let data = null;

        try {
            data = await response.json();

        } catch {
            if (response.ok) {
                throw new Error(
                    'The server returned a response ' +
                    'that is not valid JSON.'
                );
            }
        }

        // Handle HTTP errors

        if (!response.ok) {
            feedback(
                `HTTP ${response.status}` +
                (
                    response.statusText
                        ? ' · ' + response.statusText
                        : ''
                ),
                errorDetail(data, response.status),
                true
            );

            return;
        }

        // Display successful result

        render(
            data,
            requestedMode,
            text,
            (performance.now() - started) / 1000
        );

        $('feedback').hidden = true;

    } catch (err) {
        feedback(
            'Request failed',
            err instanceof Error
                ? err.message
                : 'Unexpected request error.',
            true
        );

    } finally {
        clearInterval(timer);
        setBusy(false);
    }
});