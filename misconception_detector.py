"""
StudyPilot AI - Misconception Detector

Detects likely misconceptions from a learner's answer
and maps them to prerequisite concepts.
"""


def detect_misconception(topic, student_answer, correct_answer):
    """
    Analyze a student's answer and identify a likely misconception.

    This is a transparent rule-based prototype.
    """

    answer = student_answer.lower().strip()
    correct = correct_answer.lower().strip()

    result = {
        "topic": topic,
        "is_misconception": False,
        "misconception": "",
        "related_concept": "",
        "explanation": "",
        "confidence": "Low"
    }

    # -----------------------------
    # POLYMORPHISM
    # -----------------------------
    if topic == "Polymorphism":

        if "many class" in answer or "many classes" in answer:
            result.update({
                "is_misconception": True,
                "misconception": "Confusing polymorphism with creating multiple classes.",
                "related_concept": "Classes / Objects",
                "explanation": (
                    "Polymorphism is about one interface or reference "
                    "showing different behavior depending on the object."
                ),
                "confidence": "High"
            })

        elif "inheritance" in answer and "different behavior" not in answer:
            result.update({
                "is_misconception": True,
                "misconception": "Confusing polymorphism with inheritance itself.",
                "related_concept": "Inheritance",
                "explanation": (
                    "Inheritance helps create the relationship between classes, "
                    "while polymorphism allows different implementations "
                    "to be used through a common type."
                ),
                "confidence": "Medium"
            })

        elif "same method" in answer and "different" not in answer:
            result.update({
                "is_misconception": True,
                "misconception": "Understanding method sharing but missing different behavior.",
                "related_concept": "Method Overriding",
                "explanation": (
                    "Polymorphism commonly depends on overriding, where "
                    "different classes provide different implementations."
                ),
                "confidence": "Medium"
            })

    # -----------------------------
    # INHERITANCE
    # -----------------------------
    elif topic == "Inheritance":

        if "same class" in answer:
            result.update({
                "is_misconception": True,
                "misconception": "Confusing inheritance with members inside the same class.",
                "related_concept": "Classes",
                "explanation": (
                    "Inheritance creates a relationship where a child class "
                    "acquires properties or behavior from a parent class."
                ),
                "confidence": "High"
            })

        elif "object creation" in answer:
            result.update({
                "is_misconception": True,
                "misconception": "Confusing inheritance with object creation.",
                "related_concept": "Objects",
                "explanation": (
                    "Inheritance defines a class relationship. "
                    "Object creation creates an instance of a class."
                ),
                "confidence": "High"
            })

    # -----------------------------
    # CLASSES
    # -----------------------------
    elif topic == "Classes":

        if "object" in answer and "blueprint" not in answer:
            result.update({
                "is_misconception": True,
                "misconception": "Confusing a class with an object.",
                "related_concept": "Objects",
                "explanation": (
                    "A class defines the structure and behavior, "
                    "while an object is an instance of that class."
                ),
                "confidence": "Medium"
            })

    # -----------------------------
    # OBJECTS
    # -----------------------------
    elif topic == "Objects":

        if "blueprint" in answer:
            result.update({
                "is_misconception": True,
                "misconception": "Confusing an object with a class.",
                "related_concept": "Classes",
                "explanation": (
                    "A class acts like a blueprint, while an object "
                    "is an actual instance created from that class."
                ),
                "confidence": "High"
            })

    # -----------------------------
    # GENERAL WRONG ANSWER
    # -----------------------------
    if not result["is_misconception"] and answer and answer != correct:
        result.update({
            "is_misconception": True,
            "misconception": "The answer does not match the expected concept.",
            "related_concept": topic,
            "explanation": (
                "StudyPilot needs more evidence to identify the exact "
                "misconception. A targeted diagnostic question is recommended."
            ),
            "confidence": "Low"
        })

    return result