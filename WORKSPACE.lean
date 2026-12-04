import Kiln.Workspace
open Kiln.Workspace

def workspace : WorkspaceDef := {
  workspaceName := "tyr"
  leanToolchain := "leanprover/lean4:v4.29.0"
  remoteService := "/bns/prod/kiln"
  requirements  := [
    { pkgName := "LeanTest", minVersion := { major := 0, minor := 1, patch := 0 },
      source := .gitRepo "https://github.com/cpehle/lean_test.git" "b42cd3d78716e5a2de5b640ac82d7fe3f05f2a4c" }
  ]
}
