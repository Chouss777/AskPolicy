"""Render real Streamlit elements; synthetic positives go through the real guard."""
import json
from pathlib import Path
import tomllib

import pytest
from streamlit.testing.v1 import AppTest

from integration.test_ui_cache_isolation import APP, controlled_api, sign_in, ask, visible
from security.test_refusal_indistinguishability import guarded, secured


def fixture_page(raw):
    import streamlit as st
    from askpolicy.generation.schemas import GenerationOutput
    from ui.views import ruling_fixture
    # This script exists only in AppTest; normal app has no fixture loader.
    ruling_fixture(GenerationOutput.model_validate_json(raw))


def test_positive_fixture_is_real_guard_output_with_exact_safe_citations(guarded):
    quote = '<script>alert("fixture")</script> **not markup** & النص'
    passage = guarded.passage(quote)
    payload = {'status':'answer','answer':'<img src=x onerror=alert(1)> Synthetic supported fixture.',
               'citations':[{'chunk_id':passage.child_id,'quote':quote}]}
    checked = guarded.guard(json.dumps(payload),evidence=(passage,))
    assert checked.status == 'answer'
    at = AppTest.from_function(fixture_page,args=(checked.model_dump_json(),)).run()
    assert not at.exception
    assert any(t.value == payload['answer'] for t in at.text)
    assert any(t.value == quote for t in at.text)
    assert any(t.value == '[E1]' for t in at.text)
    assert at.code[0].value == passage.child_id
    assert 'ISOLATED SYNTHETIC FIXTURE' in at.caption[0].value
    assert not at.markdown  # dynamic data is never interpreted as HTML or markdown


def test_multiple_quotes_use_stable_display_only_canonical_aliases(guarded):
    first = guarded.passage('First synthetic clause. Second synthetic clause.')
    second = guarded.passage('Other synthetic clause.',number=2)
    payload = {'status':'answer','answer':'A synthetic review is described.', 'citations':[
        {'chunk_id':first.child_id,'quote':'First synthetic clause.'},
        {'chunk_id':second.child_id,'quote':second.text},
        {'chunk_id':first.child_id,'quote':'Second synthetic clause.'}]}
    checked = guarded.guard(json.dumps(payload),evidence=(first,second))
    assert checked.status == 'answer'
    at = AppTest.from_function(fixture_page,args=(checked.model_dump_json(),)).run()
    assert not at.exception
    assert [t.value for t in at.text if t.value.startswith('[E')] == ['[E1]','[E2]','[E1]']
    assert [x.value for x in at.code] == [first.child_id,second.child_id,first.child_id]


def test_invalid_guarded_fixture_displays_only_controlled_refusal(guarded):
    payload = guarded.payload | {'citations':[{'chunk_id':'child:'+'f'*64,'quote':'private canary'}]}
    checked = guarded.guard(json.dumps(payload))
    assert checked.status == 'refusal'
    at = AppTest.from_function(fixture_page,args=(checked.model_dump_json(),)).run()
    assert not at.exception
    assert not at.code
    assert 'private canary' not in visible(at)
    assert 'Citation-checked fixture' not in visible(at)


@pytest.mark.parametrize('language',['EN','FR','AR'])
def test_real_script_language_and_rtl_without_dynamic_html(controlled_api,language):
    at = AppTest.from_file(APP).run()
    at.selectbox(key='language').set_value(language).run()
    assert not at.exception
    assert at.title[0].value == {'EN':'The policy dossier','FR':'Le dossier des politiques','AR':'ملف السياسات'}[language]
    if language == 'AR':
        assert 'dir="rtl"' in at.get('html')[0].proto.body
    else:
        assert len(at.get('html')) == 0
    from streamlit.proto.TextInput_pb2 import TextInput
    assert at.text_input(key='credential').proto.type == TextInput.PASSWORD


def test_no_positive_badge_or_source_text_from_ranked_ids(controlled_api,monkeypatch):
    from ui.client import ApiClient
    monkeypatch.setattr(ApiClient,'query',lambda *a:{'active_role':'hr','release_id':'a'*64,
        'snapshot_id':'b'*64,'results':[{'child_id':'child:'+'c'*64,'document_id':'PRIVATE-999-EN-V1'}]})
    at = ask(sign_in(AppTest.from_file(APP).run()))
    assert not at.exception
    assert not any('Backend-validated' in h.value for h in at.subheader)
    assert 'PRIVATE-999' not in visible(at) and not at.code
    assert 'No validated ruling is available' in visible(at)
    assert not any('Source text' == b.label for b in at.button)


def test_live_contract_ruling_and_exact_evidence_are_rendered_as_text(controlled_api):
    at = ask(sign_in(AppTest.from_file(APP).run()))
    assert any(h.value=='Backend-validated ruling' for h in at.subheader)
    assert 'Synthetic identity A' in visible(at)
    assert 'Synthetic exact quotation.' in visible(at)
    assert 'Synthetic policy' in visible(at) and '4. Synthetic section' in visible(at)
    assert 'child:'+'c'*64 in visible(at) and '[E1]' in visible(at)


def test_offline_theme_responsive_layout_focus_and_visible_security_controls():
    root = APP.parents[1]
    theme = tomllib.loads((root/'.streamlit/config.toml').read_text(encoding='utf-8'))
    assert theme['theme'] | {} == dict(base='light',primaryColor='#1B365D',backgroundColor='#F6F4EF',
        secondaryBackgroundColor='#FDFCF9',textColor='#181A1F',font='sans-serif',headingFont='serif',codeFont='monospace',baseRadius='6px')
    assert theme['client']['toolbarMode'] == 'minimal'
    assert theme['server']['enableXsrfProtection'] and theme['server']['enableCORS']
    assert theme['browser']['gatherUsageStats'] is False
    css = (root/'ui/styles.css').read_text(encoding='utf-8')
    assert 'https:' not in css and '@import' not in css and 'url(' not in css
    assert '@media (max-width:760px)' in css and ':focus-visible' in css
    assert 'direction:rtl' in css and '.st-key-protected' in css
    assert 'button { display:none' not in css and 'stToolbar' not in css
