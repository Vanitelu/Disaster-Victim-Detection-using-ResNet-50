import datetime
import numpy as np
import pandas as pd
import xlwt

from django.db.models import Avg, Count, Q
from django.http import HttpResponse
from django.shortcuts import redirect, render

from sklearn import svm
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from Remote_User.models import (
    ClientRegister_Model,
    detection_accuracy,
    detection_ratio,
    disaster_victim_detection,
)


def serviceproviderlogin(request):
    if request.method == "POST":
        admin = request.POST.get("username")
        password = request.POST.get("password")
        if admin == "Admin" and password == "Admin":
            detection_accuracy.objects.all().delete()
            return redirect("View_Remote_Users")
    return render(request, "SProvider/serviceproviderlogin.html")


def Find_Disaster_Victim_Detection_Type_Ratio(request):
    detection_ratio.objects.all().delete()

    kword = "No Disaster Found"
    print(kword)
    obj = disaster_victim_detection.objects.all().filter(Q(Prediction=kword))
    obj1 = disaster_victim_detection.objects.all()
    count = obj.count()
    count1 = obj1.count()
    ratio = (count / count1) * 100 if count1 else 0
    if ratio != 0:
        detection_ratio.objects.create(names=kword, ratio=ratio)

    kword1 = "Disaster Found"
    print(kword1)
    obj1 = disaster_victim_detection.objects.all().filter(Q(Prediction=kword1))
    obj11 = disaster_victim_detection.objects.all()
    count1 = obj1.count()
    count11 = obj11.count()
    ratio1 = (count1 / count11) * 100 if count11 else 0
    if ratio1 != 0:
        detection_ratio.objects.create(names=kword1, ratio=ratio1)

    obj = detection_ratio.objects.all()
    return render(
        request,
        "SProvider/Find_Disaster_Victim_Detection_Type_Ratio.html",
        {"objs": obj},
    )


def View_Remote_Users(request):
    obj = ClientRegister_Model.objects.all()
    return render(request, "SProvider/View_Remote_Users.html", {"objects": obj})


def ViewTrendings(request):
    topic = (
        disaster_victim_detection.objects.values("topics")
        .annotate(dcount=Count("topics"))
        .order_by("-dcount")
    )
    return render(request, "SProvider/ViewTrendings.html", {"objects": topic})


def charts(request, chart_type):
    chart1 = detection_ratio.objects.values("names").annotate(dcount=Avg("ratio"))
    return render(
        request,
        "SProvider/charts.html",
        {"form": chart1, "chart_type": chart_type},
    )


def charts1(request, chart_type):
    chart1 = detection_accuracy.objects.values("names").annotate(dcount=Avg("ratio"))
    return render(
        request,
        "SProvider/charts1.html",
        {"form": chart1, "chart_type": chart_type},
    )


def View_Disaster_Victim_Detection_Type(request):
    obj = disaster_victim_detection.objects.all()
    return render(
        request,
        "SProvider/View_Disaster_Victim_Detection_Type.html",
        {"list_objects": obj},
    )


def likeschart(request, like_chart):
    charts = detection_accuracy.objects.values("names").annotate(dcount=Avg("ratio"))
    return render(
        request,
        "SProvider/likeschart.html",
        {"form": charts, "like_chart": like_chart},
    )


def Download_Trained_DataSets(request):
    response = HttpResponse(content_type="application/ms-excel")
    response["Content-Disposition"] = 'attachment; filename="PredictedData.xls"'

    wb = xlwt.Workbook(encoding="utf-8")
    ws = wb.add_sheet("sheet1")

    row_num = 0
    font_style = xlwt.XFStyle()
    font_style.font.bold = True

    data = disaster_victim_detection.objects.all()
    for my_row in data:
        row_num += 1
        ws.write(row_num, 0, my_row.fid, font_style)
        ws.write(row_num, 1, my_row.location, font_style)
        ws.write(row_num, 2, my_row.victim_text, font_style)
        ws.write(row_num, 3, my_row.Prediction, font_style)

    wb.save(response)
    return response


def train_model(request):
    detection_accuracy.objects.all().delete()

    data = pd.read_csv("Datasets.csv", encoding="latin-1")

    def apply_response(Label):
        if Label == 0:
            return 0  # No Disaster Found
        elif Label == 1:
            return 1  # Disaster Found

    data["Results"] = data["Label"].apply(apply_response)
    x = data["victim_text"]
    y = data["Results"]

    cv = CountVectorizer()
    print(x)
    print(y)
    x = cv.fit_transform(data["victim_text"].apply(lambda x: np.str_(x)))

    models = []
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.20)

    # Naive Bayes
    print("Naive Bayes")
    NB = MultinomialNB()
    NB.fit(X_train, y_train)
    predict_nb = NB.predict(X_test)
    naivebayes = accuracy_score(y_test, predict_nb) * 100
    print(naivebayes)
    print(confusion_matrix(y_test, predict_nb))
    print(classification_report(y_test, predict_nb))
    models.append(("naive_bayes", NB))
    detection_accuracy.objects.create(names="Naive Bayes", ratio=naivebayes)

    # SVM Model
    print("SVM")
    lin_clf = svm.LinearSVC()
    lin_clf.fit(X_train, y_train)
    predict_svm = lin_clf.predict(X_test)
    svm_acc = accuracy_score(y_test, predict_svm) * 100
    print(svm_acc)
    print("CLASSIFICATION REPORT")
    print(classification_report(y_test, predict_svm))
    print("CONFUSION MATRIX")
    print(confusion_matrix(y_test, predict_svm))
    models.append(("svm", lin_clf))
    detection_accuracy.objects.create(names="SVM", ratio=svm_acc)

    # Logistic Regression
    print("Logistic Regression")
    reg = LogisticRegression(random_state=0, solver="lbfgs").fit(X_train, y_train)
    y_pred = reg.predict(X_test)
    lr_acc = accuracy_score(y_test, y_pred) * 100
    print("ACCURACY")
    print(lr_acc)
    print("CLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred))
    print("CONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred))
    models.append(("logistic", reg))
    detection_accuracy.objects.create(names="Logistic Regression", ratio=lr_acc)

    # Decision Tree Classifier
    print("Decision Tree Classifier")
    dtc = DecisionTreeClassifier()
    dtc.fit(X_train, y_train)
    dtcpredict = dtc.predict(X_test)
    dt_acc = accuracy_score(y_test, dtcpredict) * 100
    print("ACCURACY")
    print(dt_acc)
    print("CLASSIFICATION REPORT")
    print(classification_report(y_test, dtcpredict))
    print("CONFUSION MATRIX")
    print(confusion_matrix(y_test, dtcpredict))
    models.append(("DecisionTreeClassifier", dtc))
    detection_accuracy.objects.create(names="Decision Tree Classifier", ratio=dt_acc)

    # Neural Network (MLPClassifier)
    print("Convolutional Neural Network-CNN")
    mlpc = MLPClassifier().fit(X_train, y_train)
    y_pred = mlpc.predict(X_test)
    mlpc_acc = accuracy_score(y_test, y_pred) * 100
    print(accuracy_score(y_test, y_pred))
    print(mlpc_acc)
    print("CLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred))
    print("CONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred))
    models.append(("MLPClassifier", mlpc))
    detection_accuracy.objects.create(
        names="Convolutional Neural Network-CNN", ratio=mlpc_acc
    )

    labeled = "labeled_data.csv"
    data.to_csv(labeled, index=False)

    obj = detection_accuracy.objects.all()
    return render(request, "SProvider/train_model.html", {"objs": obj})
