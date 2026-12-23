// Shared helpers for all pages

// Served by the API under /app/: same origin. Otherwise use the local API.
const API_BASE_URL = window.location.pathname.startsWith('/app/') ? '' : 'http://127.0.0.1:8000';

async function api(path, options = {}) {
    let response;
    try {
        response = await fetch(API_BASE_URL + path, options);
    } catch (error) {
        throw new Error('Die Anwendung antwortet nicht. Läuft "python run_api.py" noch?');
    }

    const data = await response.json().catch(() => null);
    if (!response.ok) {
        const detail = data && typeof data.detail === 'string' ? data.detail : null;
        const error = new Error(detail || (data && data.error) || `Fehler ${response.status}`);
        error.data = data;
        throw error;
    }
    return data;
}

// Creates an element. Text is always set as text, never as HTML.
function el(tag, attributes = {}, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attributes)) {
        if (name.startsWith('on')) {
            node.addEventListener(name.slice(2), value);
        } else if (value !== null && value !== undefined && value !== false) {
            node.setAttribute(name, value === true ? '' : value);
        }
    }
    node.append(...children.filter(child => child !== null && child !== undefined));
    return node;
}

function money(amount, currency = 'EUR') {
    const digits = Number.isInteger(amount) ? 0 : 2;
    try {
        return new Intl.NumberFormat('de-DE', {
            style: 'currency', currency, minimumFractionDigits: digits, maximumFractionDigits: digits
        }).format(amount);
    } catch (error) {
        return `${amount} ${currency}`;
    }
}

function dateTime(value) {
    return value ? new Date(value).toLocaleString('de-AT', { dateStyle: 'medium', timeStyle: 'medium' }) : '';
}

// Addresses come from marketplaces, so only web links are allowed
function webUrl(value) {
    try {
        const url = new URL(value);
        return ['http:', 'https:'].includes(url.protocol) ? url.href : null;
    } catch (error) {
        return null;
    }
}
