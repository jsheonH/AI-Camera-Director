import os
from pathlib import Path
import streamlit as st
from services.ai_assist_service import analyze

def setting(name,default=''):
    value=os.environ.get(name)
    if value is not None:return value
    try:return st.secrets.get(name,default)
    except FileNotFoundError:return default

def render(image,facts,identity):
    with st.expander('Optional · AI photo insight'):
        key=setting('OPENAI_API_KEY');model=setting('OPENAI_MODEL')
        if not key or not model:
            st.caption('AI insight is not configured. The app owner can enable it with OPENAI_API_KEY and OPENAI_MODEL.')
            return None
        def limit(name,default):
            try:return max(0,min(int(setting(name,default)),default))
            except (TypeError,ValueError):return default
        guards={
            'enabled':str(setting('OPENAI_ENABLED','true')).lower() in ('true','1','yes'),
            'daily':limit('OPENAI_DAILY_CALL_LIMIT',100),
            'hourly':limit('OPENAI_HOURLY_CALL_LIMIT',20),
            'path':str(Path(__file__).resolve().parents[1]/'data'/'ai_usage.sqlite3'),
        }
        state=st.session_state.setdefault('_openai_assist',{'calls':0,'cache':{}})
        st.caption('One resized photo and its edit details are sent to OpenAI when you request analysis. Up to five calls per session; repeat requests use cached results. Shared hourly and daily limits also apply.')
        consent=st.checkbox('Allow this photo to be sent to OpenAI for analysis.',key='ai-consent-'+identity)
        if st.button('Analyze with AI',disabled=not consent,key='ai-request-'+identity):
            try:
                with st.spinner('Reading the scene…'):
                    record=analyze(image,facts,key,model,state,guards=guards)
                st.session_state['ai-result-'+identity]=record
            except ValueError as error:st.warning(str(error))
        result=st.session_state.get('ai-result-'+identity)
        if result:
            info=result['analysis']
            st.write(info['framing_strategy'])
            if facts.get('selected_edits'):st.write(info['recommendation_reason'])
            if info['uncertainty']:st.caption(info['uncertainty'])
            st.caption(f"{result['model']} · {result['usage']['input_tokens']} input / {result['usage']['output_tokens']} output tokens · {result['latency_ms']} ms")
        in_rate=setting('OPENAI_INPUT_USD_PER_MILLION')
        out_rate=setting('OPENAI_OUTPUT_USD_PER_MILLION')
        if in_rate and out_rate:
            try:
                cost=(state.get('input_tokens',0)*float(in_rate)+state.get('output_tokens',0)*float(out_rate))/1e6
                st.caption(f'Session token-cost estimate: US${cost:.4f} (owner-configured rates; excludes failed/incomplete-call usage).')
            except ValueError:pass
        return result
