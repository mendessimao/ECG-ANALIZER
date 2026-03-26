from flask import render_template, request
from analisar_ecg import processar_ecg_completo

def criar_rotas(app):
    @app.route("/")
    def homepage():
        return render_template("home.html")

    @app.route("/analisar")
    def analisepage():
        return render_template("analise.html")
    
    @app.route("/prever", methods=["POST"])
    def prever():
        idade = request.form.get("idade")
        sexo = request.form.get("sexo")
        ficheiro_dat = request.files.get("ficheiro_dat")
        ficheiro_hea = request.files.get("ficheiro_hea")

        resultado = processar_ecg_completo(idade, sexo, ficheiro_dat, ficheiro_hea)

        # se houver erro
        if "erro" in resultado:
            return render_template("analise.html", erro=resultado["erro"])

        # se correr bem
        return render_template(
            "analise.html",
            mensagem=resultado["mensagem"],
            previsao=resultado["previsao"],
            probabilidade=resultado["probabilidade"],
            risco=resultado["risco"],
            categoria=resultado["categoria"],
            features=resultado["features"]
        )

    @app.route("/sabermais")
    def sabermaispage():
        return render_template("sabermais.html")