from playwright.sync_api import sync_playwright

def save_session():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()

        page = context.new_page()
        page.goto("https://accounts.google.com/")

        print("👉 Login manually with bot account")
        print("om.iihglobal+aibot@gmail.com")

        input("✅ After login complete, press ENTER...")

        # ✅ SAVE SESSION
        context.storage_state(path="auth.json")

        print("✅ Session saved → auth.json")

        browser.close()

if __name__ == "__main__":
    save_session()




from playwright.sync_api import sync_playwright

def save_session():
    with sync_playwright() as p:
        browser = p.firefox.launch(headless=False)   # 🔥 CHANGED HERE
        context = browser.new_context()

        page = context.new_page()
        page.goto("https://accounts.google.com/")

        print("? Login manually with bot account")
        print("om.iihglobal+aibot@gmail.com")

        input("? After login complete, press ENTER...")

        context.storage_state(path="auth.json")

        print("? Session saved ? auth.json")

        browser.close()

if __name__ == "__main__":
    save_session()