"""Physical placement of volume and surface actors before camera fitting."""
from vtkmodules.vtkCommonMath import vtkMatrix4x4


def set_actor_patient_matrix(actor, coefficients: tuple[float, ...] | None) -> None:
    if coefficients is None:
        actor.SetUserMatrix(None)
        return
    matrix = vtkMatrix4x4()
    matrix.DeepCopy(coefficients)
    actor.SetUserMatrix(matrix)
