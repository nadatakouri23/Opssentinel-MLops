"""Agent LLM de diagnostic (OPS-23) : alarme + mesures -> diagnostic JSON vérifié.

Principe : le LLM ne reçoit QUE des faits numérotés (calculés par du code), répond en JSON, et chaque valeur qu'il
cite est vérifiée contre ces faits. Une réponse qui invente une valeur est refusée et remplacée par « inconnu ».
"""
