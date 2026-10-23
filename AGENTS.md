## 🛑 REGLA ABSOLUTA DE SEGURIDAD PRE-COMMIT
Queda terminantemente prohibido ejecutar `git commit` o `git push` sin haber ejecutado previamente `operia-diff-auditor` sobre los cambios actuales. Si detectas la intención de commitear, intercepta la acción, ejecuta el diff auditor, muestra el semáforo y espera confirmación.
