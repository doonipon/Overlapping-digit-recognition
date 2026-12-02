"""Cache tài nguyên process-global, không cache upload/prediction theo người dùng."""
import os
import streamlit as st

from .streamlit_trial import TrialError, create_resource

KEYS=('E0_CHECKPOINT_PATH','E0_CONFIG_PATH','E0_ARTIFACT_REPO',
      'E0_ARTIFACT_REVISION','ARTIFACT_READ_TOKEN')


@st.cache_resource(max_entries=1,show_spinner=False)
def get_resource():
    # Cấu hình do operator kiểm soát; thay artifact/secret phải restart hoặc clear cache.
    settings={key:os.environ[key] for key in KEYS if os.environ.get(key)}
    if not settings.get('E0_CHECKPOINT_PATH') and not settings.get('E0_CONFIG_PATH'):
        try:
            for key in KEYS:
                if key not in settings and key in st.secrets:settings[key]=st.secrets[key]
        except FileNotFoundError:
            pass
        except Exception:
            raise TrialError('Không đọc được cấu hình Secrets của ứng dụng.') from None
    return create_resource(settings)
