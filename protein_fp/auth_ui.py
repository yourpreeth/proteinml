"""Streamlit login screen. Call login_gate() before showing anything else."""
import os

import streamlit as st

from . import auth


def _setting(name, default=""):
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:       # no secrets file at all
        pass
    return os.environ.get(name, default)


@st.cache_resource
def _bootstrap():
    auth.ensure_admin(_setting("ADMIN_USERNAME"), _setting("ADMIN_PASSWORD"))
    return True


def login_gate():
    """Returns the logged-in username, or draws the login/sign-up form and stops the script."""
    _bootstrap()
    if st.session_state.get("user"):
        with st.sidebar:
            st.write("Signed in as **%s**" % st.session_state["user"])
            if st.button("Log out"):
                for k in list(st.session_state.keys()):
                    del st.session_state[k]
                st.rerun()
        return st.session_state["user"]

    allow_signup = _setting("ALLOW_SIGNUP", "true").lower() not in ("0", "false", "no")
    st.title("Protein Function Prediction")
    st.caption("Please sign in to continue.")
    tabs = st.tabs(["Sign in", "Create account"] if allow_signup else ["Sign in"])
    with tabs[0]:
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary"):
                try:
                    st.session_state["user"] = auth.authenticate(u, p)
                    st.rerun()
                except auth.AuthError as e:
                    st.error(str(e))
    if allow_signup:
        with tabs[1]:
            with st.form("signup"):
                u = st.text_input("Choose a username", help="3-32 letters, digits, _ . -")
                e = st.text_input("Email (optional)")
                p1 = st.text_input("Password", type="password",
                                   help="At least 8 characters, one capital letter and one digit")
                p2 = st.text_input("Repeat password", type="password")
                if st.form_submit_button("Create account"):
                    try:
                        if p1 != p2:
                            raise auth.AuthError("The two passwords do not match.")
                        auth.register(u, p1, e)
                        st.session_state["user"] = auth.authenticate(u, p1)
                        st.rerun()
                    except auth.AuthError as ex:
                        st.error(str(ex))
    st.stop()
