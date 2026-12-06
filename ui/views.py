"""Safe text-only views. Fixture ruling view has no production data loader."""
import streamlit as st

STARTERS = {
    'EN': {'employee':'Which remote-work procedures apply?', 'hr':'What is the leave approval procedure?',
           'finance':'What is the expense submission procedure?', 'it_security':'What are the data-handling requirements?'},
    'FR': {'employee':'Quelles procédures de télétravail appliquer ?', 'hr':"Quelle est la procédure d’approbation des congés ?",
           'finance':'Comment soumettre une note de frais ?', 'it_security':'Quelles sont les règles de traitement des données ?'},
    'AR': {'employee':'ما إجراءات العمل عن بعد؟', 'hr':'ما إجراءات الموافقة على الإجازة؟',
           'finance':'ما إجراءات تقديم المصروفات؟', 'it_security':'ما قواعد معالجة البيانات؟'},
}

COPY = {
    'EN': dict(title='The policy dossier', gate='Sovereign sign-in', token='Access token', role='Active read role',
               enter='Verify session', logout='Logout', question='Policy question', send='Search authorized policies',
               work='Inquiry desk', exhibit='Evidence & provenance', protected='Protected response',
               unavailable='No validated ruling is available. Please verify your session or try again later.',
               posture='Backend fail-closed • Uncited answers are not displayed • Production eligibility: default-deny',
               limits='This interface connects to verification and retrieval only. The API does not expose generation or source text.',
               empty='Begin with a policy question. Only your active role is sent to the backend.',
               source='Source text and section titles are unavailable through this API. No evidence is reconstructed from IDs.',
               session='Backend-verified session · user name unavailable', query='Ask about policy',
               chips=('What are the policy procedures?', 'Which requirements apply to this request?')),
    'FR': dict(title='Le dossier des politiques', gate='Connexion institutionnelle', token="Jeton d’accès", role='Rôle de lecture actif',
               enter='Vérifier la session', logout='Déconnexion', question='Question de politique', send='Rechercher les politiques autorisées',
               work='Bureau des demandes', exhibit='Preuves et provenance', protected='Réponse protégée',
               unavailable='Aucune réponse validée disponible. Vérifiez votre session ou réessayez plus tard.',
               posture='Contrôles backend fermés par défaut • Aucune réponse sans citation affichée • Éligibilité de production : refus par défaut',
               limits="Cette interface utilise uniquement la vérification et la recherche. L’API n’expose ni génération ni texte source.",
               empty='Commencez par une question. Seul votre rôle actif est transmis au backend.',
               source="Texte source et titres de section indisponibles via cette API. Aucune preuve n’est reconstruite à partir des identifiants.",
               session='Session vérifiée par le backend · nom indisponible', query='Interroger une politique',
               chips=('Quelles sont les procédures applicables ?', 'Quelles exigences concernent cette demande ?')),
    'AR': dict(title='ملف السياسات', gate='تسجيل الدخول المؤسسي', token='رمز الوصول', role='دور القراءة النشط',
               enter='التحقق من الجلسة', logout='تسجيل الخروج', question='سؤال حول السياسة', send='البحث في السياسات المصرح بها',
               work='مكتب الاستفسارات', exhibit='الأدلة والمصدر', protected='استجابة محمية',
               unavailable='لا تتوفر إجابة معتمدة. يرجى التحقق من الجلسة أو المحاولة لاحقاً.',
               posture='تحقق على الخادم • لا تُعرض إجابات بلا استشهاد • أهلية الإنتاج مرفوضة افتراضياً',
               limits='تتصل الواجهة بالتحقق والبحث فقط. لا تعرض الواجهة البرمجية توليد الإجابات أو النصوص المصدرية.',
               empty='ابدأ بسؤال حول السياسة. يُرسل دورك النشط فقط إلى الخادم.',
               source='النصوص المصدرية وعناوين الأقسام غير متاحة. لا تُستنتج الأدلة من المعرفات.',
               session='جلسة تحقق منها الخادم · اسم المستخدم غير متاح', query='اسأل عن سياسة',
               chips=('ما الإجراءات المطلوبة؟', 'ما المتطلبات التي تنطبق على هذا الطلب؟')),
}


def protected(language='EN'):
    c = COPY[language]
    with st.container(key='protected'):
        st.subheader(c['protected'])
        st.text(c['unavailable'])


def ruling(response, language='EN'):
    """Render a typed backend response, never model/request-provided authority."""
    if response.get('status')!='answer' or response.get('validation_status')!='validated' or not response.get('citations'):
        protected(language)
        return
    with st.container(key='ruling'):
        st.subheader('Backend-validated ruling')
        with st.container(key='verification'):
            st.text('✓ Backend citation checks passed')
        st.text(response['answer'])
        aliases = {}
        for citation in response['citations']:
            alias = aliases.setdefault(citation['chunk_id'],f'E{len(aliases)+1}')
            st.text(f'[{alias}]')


def ruling_fixture(output, language='EN'):
    """ISOLATED TESTS ONLY: caller supplies real guard output from synthetic evidence.

    Main app never calls this view: no validated-answer HTTP contract exists.
    This renderer performs no authorization and cannot upgrade arbitrary data.
    """
    st.caption('ISOLATED SYNTHETIC FIXTURE — not a live backend response')
    if output.status != 'answer':
        protected(language)
        return
    with st.container(key='ruling'):
        st.subheader('Citation-checked fixture')
        with st.container(key='verification'):
            st.text('✓ Citation mechanics checked · synthetic fixture')
        st.text(output.answer)
        aliases = {}
        for citation in output.citations:
            alias = aliases.setdefault(citation.chunk_id, f'E{len(aliases)+1}')
            st.text(f'[{alias}]')  # display aliases only; original canonical ID retained
            st.text(citation.quote)
            st.code(citation.chunk_id, language=None)
