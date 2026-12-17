from app import app as application


class VercelPathFix:
    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "")
        for prefix in ("/api/index.py", "/api/index"):
            if path == prefix:
                environ["PATH_INFO"] = "/"
                break
            if path.startswith(prefix + "/"):
                environ["PATH_INFO"] = path[len(prefix) :]
                break
        environ["SCRIPT_NAME"] = ""
        return self.wsgi_app(environ, start_response)


app = VercelPathFix(application)