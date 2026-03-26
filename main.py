from flask import Flask
from routes import criar_rotas

app = Flask(__name__, template_folder="templates")

criar_rotas(app)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)