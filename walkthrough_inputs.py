"""Separate walkthrough reproduction using the sample inputs shown in the task prompt."""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("WALKTHROUGH REPRODUCTION")
print("study_hours:", study_hours.tolist())
print("quiz_marks:", quiz_marks.tolist())
print("mean:", round(float(np.mean(study_hours)), 4))
print("median:", round(float(np.median(study_hours)), 4))
print("population variance:", round(float(np.var(study_hours, ddof=0)), 4))
print("sample variance:", round(float(np.var(study_hours, ddof=1)), 4))
print("dot product:", int(np.dot([1, 2, 3], [4, 5, 6])))
print("correlation:", round(float(np.corrcoef(study_hours, quiz_marks)[0, 1]), 4))
