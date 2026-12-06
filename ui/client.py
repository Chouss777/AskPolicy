"""Bounded local HTTP transport; the backend alone verifies authority."""
from dataclasses import dataclass
import json
import re
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import HTTPError

ROLES = ("employee", "hr", "finance", "it_security")
MAX_BYTES = 65536


class BoundaryError(ValueError):
    def __init__(self, status=503):
        self.status = status if status in (401, 403, 422, 503) else 503
        super().__init__("BACKEND_UNAVAILABLE")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise BoundaryError()


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BoundaryError()
        result[key] = value
    return result


@dataclass(frozen=True, repr=False)
class ApiClient:
    base_url: str = "http://127.0.0.1:8000"

    def __post_init__(self):
        try:
            u = urlsplit(self.base_url)
            valid = (u.scheme in ("http", "https") and u.hostname in ("api", "localhost", "127.0.0.1", "::1")
                     and u.port == 8000 and not (u.username or u.password or u.query or u.fragment)
                     and u.path in ("", "/"))
        except ValueError:
            valid = False
        if not valid:
            raise BoundaryError()

    def request(self, path, token, role, payload=None, *, identity=False):
        if path not in ("/auth/verify", "/retrieval/search") or role not in ROLES:
            raise BoundaryError(403)
        if type(token) is not str or not token or len(token) > 16384 or any(c.isspace() for c in token):
            raise BoundaryError(401)
        try:
            body = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        except Exception:
            raise BoundaryError(422) from None
        if body is not None and len(body) > 32768:
            raise BoundaryError(422)
        suffix = '?display_identity=true' if identity and path=='/auth/verify' else ''
        request = Request(self.base_url.rstrip('/') + path + suffix, data=body, method='GET' if body is None else 'POST',
                          headers={'Authorization': 'Bearer '+token, 'X-Active-Role': role,
                                   'Content-Type': 'application/json', 'Cache-Control': 'no-store'})
        try:
            # Do not forward bearer tokens through environment proxies or redirects.
            timeout = 95 if type(payload) is dict and payload.get('response_mode')=='generation' else 5
            with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=timeout) as response:
                raw = response.read(MAX_BYTES + 1)
                if response.status != 200 or response.headers.get('Cache-Control', '').lower() != 'no-store' or len(raw) > MAX_BYTES:
                    raise BoundaryError()
                value = json.loads(raw.decode('utf-8'), object_pairs_hook=unique,
                                   parse_constant=lambda _: (_ for _ in ()).throw(BoundaryError()))
                if type(value) is not dict:
                    raise BoundaryError()
                return value
        except HTTPError as error:
            status = error.code
            error.close()
            raise BoundaryError(status) from None
        except Exception:
            raise BoundaryError() from None

    def verify(self, token, role):
        value = self.request('/auth/verify', token, role)
        if value != {'authenticated': True, 'active_role': role} or value.get('authenticated') is not True:
            raise BoundaryError()
        return role

    def session(self, token, role):
        value = self.request('/auth/verify',token,role,identity=True)
        if (set(value) != {'authenticated','active_role','display_identity'} or value['authenticated'] is not True
            or value['active_role'] != role or type(value['display_identity']) is not str
            or not value['display_identity'].strip() or len(value['display_identity'])>16384):
            raise BoundaryError()
        return value['display_identity']

    def query(self, token, role, question, language):
        if type(question) is not str or not question.strip() or len(question)>4096 or language not in ('en','fr','ar'):
            raise BoundaryError(422)
        value = self.request('/retrieval/search',token,role,{'query':question,'language':language,'response_mode':'generation'})
        if (set(value) != {'active_role','display_identity','status','validation_status','answer','refusal_reason','citations','release_id','snapshot_id'}
            or value['active_role'] != role or type(value['display_identity']) is not str or not value['display_identity'].strip()):
            raise BoundaryError()
        if value['status']=='refusal':
            if (value['validation_status']!='refused' or value['answer'] is not None or value['citations']!=[]
                or value['refusal_reason']!='unavailable' or value['release_id'] is not None or value['snapshot_id'] is not None):
                raise BoundaryError()
            return value
        if (value['status']!='answer' or value['validation_status']!='validated' or value['refusal_reason'] is not None
            or type(value['answer']) is not str or not value['answer'].strip() or len(value['answer'])>16384
            or type(value['citations']) is not list or not 1<=len(value['citations'])<=32):
            raise BoundaryError()
        for name in ('release_id','snapshot_id'):
            if type(value[name]) is not str or not re.fullmatch('[0-9a-f]{64}',value[name]):
                raise BoundaryError()
        for citation in value['citations']:
            if type(citation) is not dict or set(citation)!={'chunk_id','quote','document_id','document_title','section_heading'}:
                raise BoundaryError()
            if type(citation['chunk_id']) is not str or not re.fullmatch('child:[0-9a-f]{64}',citation['chunk_id']):
                raise BoundaryError()
            if type(citation['document_id']) is not str or not re.fullmatch(r'[A-Z]+-[0-9]{3}-(FR|EN|AR)-V[1-9][0-9]*',citation['document_id']):
                raise BoundaryError()
            for name in ('quote','document_title','section_heading'):
                text = citation[name]
                if text is None and name=='section_heading':
                    continue
                if type(text) is not str or not text.strip() or len(text)>16384:
                    raise BoundaryError()
        # Typed HTTP display data only. Citation authority was established on the backend.
        return value

    def search(self, token, role, question):
        if type(question) is not str or not question.strip() or len(question) > 4096:
            raise BoundaryError(422)
        value = self.request('/retrieval/search', token, role, {'query': question})
        if set(value) != {'active_role', 'release_id', 'snapshot_id', 'results'} or value['active_role'] != role:
            raise BoundaryError()
        for key in ('release_id', 'snapshot_id'):
            if type(value[key]) is not str or not re.fullmatch('[0-9a-f]{64}', value[key]):
                raise BoundaryError()
        rows = value['results']
        if type(rows) is not list or len(rows) > 20:
            raise BoundaryError()
        seen = set()
        for row in rows:
            if type(row) is not dict or set(row) != {'child_id', 'parent_id', 'document_id', 'rrf_score', 'bm25_rank', 'faiss_rank'}:
                raise BoundaryError()
            for key, prefix in (('child_id', 'child'), ('parent_id', 'parent')):
                if type(row[key]) is not str or not re.fullmatch(prefix+':[0-9a-f]{64}', row[key]):
                    raise BoundaryError()
            if row['child_id'] in seen or type(row['document_id']) is not str or not re.fullmatch(r'[A-Z]+-[0-9]{3}-(FR|EN|AR)-V[1-9][0-9]*', row['document_id']):
                raise BoundaryError()
            seen.add(row['child_id'])
        # Metadata is display data, never evidence or citation/eligibility proof.
        return value
