"""Build the editable report and its four figures from aggregate results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLOTS = ROOT / "report_figures"
ORDER = ["logistic", "svm", "least_squares", "tree", "kmeans"]
NAMES = ["Logistic regression", "Linear SVM", "Linear regression", "Decision tree", "K-means"]
BLUE, TEAL, ORANGE = "#234d61", "#147b71", "#b16230"
REPO = "https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment"
FOLDER = REPO + "/tree/member/muscat/work/muscat/final%20assignment%20to%20submit"


def read(name):
    return json.loads((RESULTS / name).read_text())


def save_plot(fig, name):
    p = PLOTS / (name + ".png")
    fig.savefig(p, dpi=170, bbox_inches="tight", pad_inches=.08, facecolor="white")
    plt.close(fig)
    return p


def simple_axis(ax, grid="y"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors="#253e47")
    ax.grid(axis=grid, color="#dbe2e2", linewidth=.7)
    ax.set_axisbelow(True)


def figures(metrics, original, transfer):
    PLOTS.mkdir(exist_ok=True)
    families = metrics["families"]
    fig, ax = plt.subplots(figsize=(7.25, 2.95))
    items = [families[k] for k in ORDER] + [metrics["majority"]]
    y = np.arange(len(items))
    for shift, key, color, label in [(-.17, "macro_f1", TEAL, "Macro-F1"), (.17, "accuracy", BLUE, "Accuracy")]:
        bars = ax.barh(y+shift, [v[key]*100 for v in items], height=.29, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v[key]:.1%}" for v in items], padding=3, fontsize=8)
    ax.set(yticks=y, yticklabels=NAMES+["Always choose paid work"], xlim=(0, 85), xticks=[0,20,40,60,80])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    simple_axis(ax, "x")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,frameon=False,fontsize=9)
    overview = save_plot(fig,"01_model_comparison")

    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    rows = np.array([np.asarray(families[k]["confusion"]) for k in ORDER])
    recalls = rows.diagonal(axis1=1,axis2=2)/rows.sum(axis=2)
    ax.imshow(recalls,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    for i in range(len(ORDER)):
        for j in range(3):
            v=recalls[i,j]
            ax.text(j,i,f"{v:.1%}",ha="center",va="center",fontsize=10,color="white" if v>.57 else "#152c38")
    ax.set(yticks=np.arange(5),yticklabels=NAMES,xticks=np.arange(3),xticklabels=["Paid work","Retirement","Other status"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,labelsize=9)
    ax.spines[:].set_visible(False)
    classes = save_plot(fig,"02_class_recall")

    fig, ax = plt.subplots(figsize=(7.2, 2.28))
    x = np.arange(4)
    for i,(name,color) in enumerate([("logistic",BLUE),("svm",TEAL),("tree",ORANGE)]):
        rates = original[original.family.eq(name)&original.original_code.ge(5)].sort_values("original_code").correct_group_rate
        bars=ax.bar(x+(i-1)*.25,rates*100,width=.23,color=color,label=NAMES[ORDER.index(name)])
        ax.bar_label(bars,labels=[f"{v:.0%}" for v in rates],fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=["Homemaker","Student","Unemployed","Other answer"],ylim=(0,100),yticks=[0,25,50,75,100])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    simple_axis(ax)
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1),frameon=False,fontsize=8.5)
    errors = save_plot(fig,"03_original_answer_recall")

    fig, ax=plt.subplots(figsize=(7.15,2.12))
    for idx,fold in enumerate(transfer["folds"]):
        low=100*fold["unseen"]["macro_f1"]
        high=100*fold["mixed"]["macro_f1"]
        ax.hlines(idx,low,high,color="#8396a0",lw=1.7)
        ax.scatter(low,idx,s=39,color=ORANGE,zorder=3,label="Countries held out" if idx==0 else None)
        ax.scatter(high,idx,s=39,color=BLUE,zorder=3,label="Countries represented" if idx==0 else None)
        ax.text(low-.35,idx,f"{low:.1f}%",ha="right",va="center",fontsize=8)
        ax.text(high+.35,idx,f"{high:.1f}%",ha="left",va="center",fontsize=8)
    ax.set(yticks=np.arange(5),yticklabels=[f"Group {n}" for n in range(1,6)],xlim=(55,78),xticks=[55,60,65,70,75])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    simple_axis(ax,"x")
    ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1),frameon=False,fontsize=8.5)
    geo = save_plot(fig,"04_country_comparison")
    return overview,classes,errors,geo


def hyperlink(p, label, url):
    relation=p.part.relate_to(url,RT.HYPERLINK,is_external=True)
    node=OxmlElement("w:hyperlink");node.set(qn("r:id"),relation)
    run=OxmlElement("w:r");properties=OxmlElement("w:rPr")
    color=OxmlElement("w:color");color.set(qn("w:val"),"11675E");properties.append(color)
    line=OxmlElement("w:u");line.set(qn("w:val"),"single");properties.append(line)
    run.append(properties)
    text=OxmlElement("w:t");text.text=label;run.append(text);node.append(run);p._p.append(node)


def page(doc, name):
    p=doc.add_heading(name,level=1)
    p.paragraph_format.page_break_before=True


def table(doc, headers, rows, widths, numeric=()):
    t=doc.add_table(rows=0,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for j,w in enumerate(widths):t.columns[j].width=Inches(w)
    for i,values in enumerate([headers,*rows]):
        for j,(cell,value) in enumerate(zip(t.add_row().cells,values)):
            cell.width=Inches(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade=OxmlElement("w:shd")
            shade.set(qn("w:fill"),"234D61" if i==0 else ("EEF3F2" if i%2 else "FCFCFA"))
            cell._tc.get_or_add_tcPr().append(shade)
            p=cell.paragraphs[0]
            p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3);p.paragraph_format.line_spacing=1.04
            if j in numeric:p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
            r=p.add_run(str(value));r.font.size=Pt(10);r.bold=i==0
            if i==0:r.font.color.rgb=RGBColor.from_string("FFFFFF")
    doc.add_paragraph().paragraph_format.line_spacing=Pt(2)


def chart(doc, file, caption):
    p=doc.add_paragraph()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after=Pt(1)
    p.add_run().add_picture(str(file),width=Inches(6.27))
    p=doc.add_paragraph()
    p.paragraph_format.space_after=Pt(6)
    r=p.add_run(caption);r.font.size=Pt(9.5);r.italic=True


def main():
    m=read("metrics.json");sel=read("selection.json");dec=read("decision_analysis.json");tr=read("country_transfer.json")
    orig=pd.read_csv(RESULTS/"original_answer_errors.csv")
    scorefig,recfig,subfig,geofig=figures(m,orig,tr)
    doc=Document();section=doc.sections[0]
    section.page_width=Cm(21);section.page_height=Cm(29.7)
    section.left_margin=Cm(2.1);section.right_margin=Cm(2.1)
    section.top_margin=Cm(1.95);section.bottom_margin=Cm(1.65)
    section.header_distance=Cm(.75);section.footer_distance=Cm(.75)
    styles=doc.styles
    for name,size,col in [("Normal",11.5,"20333B"),("Title",30,"000000"),("Heading 1",23,"163543"),("Heading 2",14,"11675E")]:
        st=styles[name];st.font.name="Calibri";st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string(col)
        st.paragraph_format.space_before=Pt(0 if name in ["Title","Heading 1","Normal"] else 7)
        st.paragraph_format.space_after=Pt(7 if name=="Normal" else 5);st.paragraph_format.line_spacing=1.115
    for b in styles["Title"]._element.xpath(".//w:pBdr"):b.getparent().remove(b)
    for p,label in [(section.header.paragraphs[0],"University of Malta  ·  ICS5110 Applied Machine Learning"),
                    (section.footer.paragraphs[0],"World Values Survey Wave 7  ·  Question 279")]:
        p.style="Normal";r=p.add_run(label);r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string("415F66")
    fp=section.footer.paragraphs[0];fp.add_run("     /     ");field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");fp._p.append(field)
    doc.core_properties.title="Comparing five ways to predict employment status"
    doc.core_properties.author="Matthias Muscat";doc.core_properties.last_modified_by="Matthias Muscat"
    doc.core_properties.comments=""
    text=doc.add_paragraph
    def heading(title):doc.add_heading(title,level=2)
    doc.add_paragraph(doc.core_properties.title,"Title")
    text("Matthias Muscat  ·  Group study of employment status  ·  29 November 2026")
    text("Our group chose a question from the World Values Survey. Can twelve background fields tell us whether someone is in paid work, retired, or in another employment situation? We used question Q279, the respondent’s own description of their current employment. We compared five methods on exactly the same people.")
    text("Logistic regression gave the best overall result. It classified 14,113 of 19,195 test respondents correctly. Linear SVM came close and found more people in the hardest group. K-means struggled because respondents with similar backgrounds often reported different employment statuses.")
    heading("How the five methods compared")
    chart(doc,scorefig,"Figure 1. Held-out results. Accuracy counts all correct answers. Macro-F1 gives each of the three employment groups equal weight.")
    text("The baseline always predicts paid work. It gets 59.30% accuracy because paid workers are the largest group, but it misses every retired person and everyone in the other-status group. Its macro-F1 is only 24.82%. This is why we used macro-F1 to choose between methods.")

    page(doc,"Data and a fair test")
    text("We used the Wave 7 cross-national file, version 6.0.0. Of 97,220 respondents, 95,987 across 66 country or territory codes gave one of the eight valid employment answers. We excluded 1,233 records with no usable employment answer. We kept 11,612 respondents with at least one missing input, including cases where location data were unavailable.")
    table(doc,["Output","Original survey answers","Train","Test"],[
        ["Paid work","1 full-time, 2 part-time, 3 self-employed","45,605","11,382"],
        ["Retired","4 retired or pensioned","9,665","2,414"],
        ["Other status","5 homemaker, 6 student, 7 unemployed, 8 other","21,522","5,399"],
        ["Total","","76,792","19,195"]],[1.18,3.38,1.02,1.02],(2,3))
    heading("What the models could see")
    text("We used age (Q262), education (Q275), health (Q47) and sex (Q260), alongside household income (Q288), financial satisfaction (Q50), household size (Q270) and children (Q274). The four location fields were country, region within country, urban or rural setting, and town size.")
    text("These inputs give information about retirement, study, household circumstances and local labour markets. We left out occupation, spouse-only questions and recoded versions of employment because they could give away the answer. Income and employment were measured at the same interview, so this is a classification of current status.")
    heading("How we selected settings")
    text("We kept the earlier respondent split and training folds. Another 417 people had answered Q279 but lacked a usable answer to the earlier splitting question. We placed 333 in training and 84 in testing using a seeded split that preserved the employment mix.")
    text("Inside each of five training folds we filled missing numeric values with the training median, scaled numeric fields and encoded categories. A genuine zero, such as zero children, stayed zero. We pooled categories seen fewer than 20 times. For the three linear methods, a six-knot curve let the relationship between age and work change over a lifetime.")
    text("We selected model settings and class-score multipliers using average validation macro-F1, then refitted each method on all training respondents. The test set was reserved for comparing the fitted methods. Some of these respondents had appeared in earlier exploratory work, so a future survey wave would be a stronger independent test.")

    page(doc,"Why the models performed differently")
    chart(doc,recfig,"Figure 2. Recall is the percentage of each actual class that was correctly identified. Read down a column to compare methods on the same people.")
    text("Logistic regression estimates three class probabilities. Linear SVM learns boundaries between classes. Both could follow the age curve. In training, fewer than 1% of respondents under 25 were retired, compared with 79.5% of those aged 75 or over. When we shuffled age, test macro-F1 fell by 26.92 percentage points for logistic regression and 27.69 for SVM.")
    text("The two methods made different mistakes. Logistic regression found more paid workers. SVM found more retirees and more people with another status. Logistic regression also relied on place. Shuffling country and region together lowered its score by 10.25 percentage points. That tells us how the model used location in this sample.")
    text("Linear regression fitted a separate yes-or-no indicator for each class. This avoids treating paid work, retirement and other status as a numbered scale. It came third overall. A decision tree split people into groups using cutoffs. Increasing its maximum depth from 4 to 14 improved validation macro-F1 from 67.11% to 68.66%, but its score still trailed the three linear methods.")
    text("K-means first grouped respondents by how similar their inputs were. We then used training answers to label the clusters. Increasing the number of clusters from 3 to 36 improved validation macro-F1 from 36.87% to 48.62%. Only six of the 36 clusters predicted other status, and K-means found just 26.9% of that class on test.")

    page(doc,"How close the results were")
    rows=[]
    for k,n in zip(ORDER,NAMES):
        v=m["families"][k];cv=sel["families"][k]["selected"]["cv_macro_f1"];lo,hi=v["macro_f1_95_interval"]
        rows.append([n,f"{cv:.1%}",f"{v['macro_f1']:.2%}",f"{100*lo:.2f}–{100*hi:.2f}%",f"{v['accuracy']:.2%}"])
    table(doc,["Method","Validation macro-F1","Test macro-F1","95% test interval","Test accuracy"],rows,[1.63,1.25,1.12,1.52,1.08],(1,2,3,4))
    text("Logistic regression led SVM by only 0.36 percentage points in test macro-F1. We compared their decisions on the same respondents in 5,000 resamples, keeping the observed number in each class. The 95% interval for the lead was 0.010 to 0.695 percentage points. Both methods gave very similar results.")
    text("The main scores give each respondent equal weight. Applying the survey weight W_WEIGHT to the test scores kept all five methods in the same order. Weighted macro-F1 was 71.51% for logistic regression and 71.15% for SVM.")
    heading("What the combined class hides")
    chart(doc,subfig,"Figure 3. Share assigned to the correct broad class, using each original answer as the denominator. The three methods shown illustrate different error patterns.")
    text("Logistic regression found 805 of 1,133 students and 698 of 1,433 unemployed people. That is a 22.3 percentage-point gap inside one class. The tree recognised students most often of the three methods shown and missed the largest share of unemployed people.")
    text("One unemployed respondent received a paid-work probability of about 99% from logistic regression. There were 73 unemployed respondents predicted as paid workers with a paid-work probability of at least 90%. A reviewer could ask about current work directly. The background fields alone cannot confirm it.")

    page(doc,"When the cost of a mistake changes the choice")
    text("Suppose a survey team wants to invite people who report another status to a follow-up. Missing someone loses their perspective. An unnecessary invitation takes time. To illustrate the trade-off, we counted a missed other-status case as three units, every other wrong class as one and a correct prediction as zero. These are example costs.")
    rows=[]
    for k,n in zip(ORDER,NAMES):
        f=dec["families"][k];rows.append([n,*[f"{f[key]:,}" for key in ("unit_cost_errors","missed_other","cost_with_three_for_missed_other")]])
    table(doc,["Method","All errors","Other-status cases missed","Total cost"],rows,[1.89,1.2,2.06,1.45],(1,2,3))
    text("Logistic regression made 132 fewer mistakes overall than SVM. SVM missed 124 fewer other-status respondents and cost 116 units less under the three-unit rule. The two methods tie when a miss costs about 2.06 times another error. This calculation also charges one unit for confusing retirement with paid work.")
    heading("What happens if we invite more people")
    text("Each model chose the class with the highest adjusted score. Validation selected logistic multipliers of 1 for paid work, 1 for retired and 1.5 for other status. We then tried increasing only the other-status multiplier from 1 to 2 as a separate test. Among 6,760 respondents aged 18–34, 2,717 actually reported other status.")
    rows=[]
    for k,n in zip(ORDER,NAMES):
        low,high=dec["families"][k]["young_group_sensitivity"]
        rows.append([n,*[f"{v:,}" for v in (low["true_other_found_18_34"],high["true_other_found_18_34"],low["false_other_18_34"],high["false_other_18_34"])]])
    table(doc,["Method","Found at ×1","Found at ×2","False invites at ×1","False invites at ×2"],rows,[1.64,1.06,1.06,1.42,1.42],(1,2,3,4))
    text("For logistic regression, the higher multiplier found 492 more people in the intended group and added 654 false invitations. The dashboard lets the reader make the same comparison for each method. We kept the validation-selected rule for the main results.")

    page(doc,"Testing the model in different countries")
    text("The main split has people from the same countries in training and testing. We checked what happens when a test person’s country is entirely missing from training. We divided the 66 country or territory codes into five groups. Each control model had the same number of training people in each class and included people from the test countries.")
    chart(doc,geofig,"Figure 4. Logistic regression test macro-F1 for five groups of countries. Each pair uses the same test people. Both fits used C = 1 and equal class multipliers.")
    text("The score was lower in all five groups when the countries were held out. Across the same 19,195 respondents, pooled macro-F1 fell from 70.20% to 62.93%. These two scores use the fixed rule in Figure 4. The main comparison used settings selected on training folds.")
    text("Even within the main split, the other-status group was hard to identify in the two largest country samples. Logistic regression found 52 of 136 in Canada (38.2%) and 54 of 143 in Indonesia (37.8%), compared with 61.5% across the full test set. These differences can reflect who was surveyed and local circumstances.")
    heading("Conclusion")
    text("For comparing the three employment groups in these survey samples, we would use logistic regression. It gave the best balance across classes. For a follow-up in which a missed other-status case carries the three-unit cost, we would choose SVM. Before using either in another country, we would test it there.")
    heading("Data and study files")
    p=text();hyperlink(p,"World Values Survey Wave 7, version 6.0.0","https://doi.org/10.14281/18241.24");p.add_run("   ·   ");hyperlink(p,"WVS questionnaire, Q279 on page 20","https://www.worldvaluessurvey.org/docs/EVS_WVS_Joint_v1_0_0_bq_WVS7.pdf#page=20")
    p=text();hyperlink(p,"Report, figures, code, results and dashboard",FOLDER)
    doc.save(ROOT/"Q279_Employment_Report.docx")


if __name__=="__main__":
    main()
