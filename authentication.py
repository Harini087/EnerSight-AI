
import streamlit as st
import json
import hashlib
import os
import hmac
import html

# Always use the database folder beside this Python file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, "database", "users.json")


# LOAD USERS
def load_users():

    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)

    if not os.path.exists(USERS_FILE):
        return {}

    # Try different encodings to recover the existing file
    encodings = ["utf-8-sig", "utf-16", "cp1252", "latin-1"]

    for encoding in encodings:
        try:
            with open(USERS_FILE, "r", encoding=encoding) as file:
                users = json.load(file)

            if isinstance(users, dict):
                return users

        except (UnicodeDecodeError, UnicodeError, json.JSONDecodeError):
            continue

        except OSError as error:
            raise RuntimeError(
                f"Could not read user database: {error}"
            )

    raise RuntimeError(
        "Your user database could not be read. "
        "The original users.json file has not been modified."
    )


# SAVE USERS
def save_users(users):

    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)

    temporary_file = USERS_FILE + ".tmp"

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(users, file, indent=4, ensure_ascii=False)

    os.replace(temporary_file, USERS_FILE)


# SECURE PASSWORD HASHING
def hash_password(password):

    salt = os.urandom(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        600000
    )

    return (
        "pbkdf2_sha256$600000$"
        + salt.hex()
        + "$"
        + password_hash.hex()
    )


# VERIFY PASSWORD
def verify_password(password, stored_hash):

    if not isinstance(stored_hash, str):
        return False

    if stored_hash.startswith("pbkdf2_sha256$"):

        try:
            algorithm, iterations, salt, expected_hash = stored_hash.split("$")

            if algorithm != "pbkdf2_sha256":
                return False

            iteration_count = int(iterations)

            if not 1 <= iteration_count <= 10000000:
                return False

            actual_hash = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                bytes.fromhex(salt),
                iteration_count
            )

            return hmac.compare_digest(
                actual_hash.hex(),
                expected_hash
            )

        except (ValueError, TypeError):
            return False

    # OLD SHA256 PASSWORD SUPPORT
    old_hash = hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()

    return hmac.compare_digest(old_hash, stored_hash)


# CUSTOM ERROR MESSAGE
def show_error(message):

    safe_message = html.escape(message)

    st.markdown(
        f"""
        <div style="
            background-color: #FEE2E2;
            color: #991B1B !important;
            padding: 12px;
            border-radius: 8px;
            border: 1px solid #FCA5A5;
            font-weight: 600;
            margin: 8px 0;
        ">
            {safe_message}
        </div>
        """,
        unsafe_allow_html=True
    )


# CUSTOM SUCCESS MESSAGE
def show_success(message):

    safe_message = html.escape(message)

    st.markdown(
        f"""
        <div style="
            background-color: #DCFCE7;
            color: #14532D !important;
            padding: 12px;
            border-radius: 8px;
            border: 1px solid #86EFAC;
            font-weight: 600;
            margin: 8px 0;
        ">
            {safe_message}
        </div>
        """,
        unsafe_allow_html=True
    )


# CUSTOM SIDEBAR LOGIN MESSAGE
def show_logged_in(username):

    safe_username = html.escape(str(username))

    st.sidebar.markdown(
        f"""
        <div style="
            background-color: #DCFCE7;
            color: #14532D !important;
            padding: 14px;
            border-radius: 10px;
            border: 1px solid #86EFAC;
            font-size: 15px;
            font-weight: 700;
            margin-bottom: 12px;
        ">
            <span style="color: #166534 !important;">
                ● Logged in
            </span>
            <br>
            <span style="
                color: #14532D !important;
                font-size: 14px;
            ">
                User: {safe_username}
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )


# MAIN AUTHENTICATION
def show_authentication():

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if st.session_state.logged_in:

        show_logged_in(st.session_state.username)

        if st.sidebar.button("Logout", key="logout_button"):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.rerun()

        return True

    st.title("⚡ EnerSight AI")
    st.subheader("User Authentication")

    login_tab, register_tab = st.tabs(["Login", "Register"])

    # LOGIN
    with login_tab:

        username = st.text_input(
            "Username",
            key="login_username"
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", key="login_button"):

            try:
                users = load_users()

                if (
                    username in users
                    and verify_password(password, users[username])
                ):

                    # Upgrade old SHA256 hashes after successful login
                    if not users[username].startswith("pbkdf2_sha256$"):

                        users[username] = hash_password(password)
                        save_users(users)

                    st.session_state.logged_in = True
                    st.session_state.username = username

                    st.rerun()

                else:
                    show_error(
                        "Invalid username or password. Please try again."
                    )

            except RuntimeError as error:
                show_error(str(error))

    # REGISTRATION
    with register_tab:

        new_username = st.text_input(
            "Create Username",
            key="register_username"
        )

        new_password = st.text_input(
            "Create Password",
            type="password",
            key="register_password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="confirm_password"
        )

        if st.button("Register", key="register_button"):

            try:
                users = load_users()

                if not new_username.strip() or not new_password:
                    show_error("Please fill in all fields.")

                elif new_username in users:
                    show_error("Username already exists.")

                elif new_password != confirm_password:
                    show_error("Passwords do not match.")

                elif len(new_password) < 8:
                    show_error(
                        "Password must contain at least 8 characters."
                    )

                else:
                    users[new_username] = hash_password(new_password)
                    save_users(users)

                    show_success(
                        "Registration successful! Please log in."
                    )

            except RuntimeError as error:
                show_error(str(error))

    return False
