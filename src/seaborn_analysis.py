import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path


def group_attendance(attendance_percent):
    if attendance_percent < 70:
        return "Low"
    elif attendance_percent < 85:
        return "Medium"
    else:
        return "High"


def main():
    sns.set_theme(style="whitegrid")

    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    csv_path = project_dir / "data" / "student_performance_analysis.csv"
    images_dir = project_dir / "images"
    images_dir.mkdir(exist_ok=True)

    df = pd.read_csv(csv_path)
    df["attendance_group"] = df["attendance_percent"].apply(group_attendance)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="hours_studied", y="test_score")
    plt.title("Study Time vs Test Score")
    plt.xlabel("Hours Studied")
    plt.ylabel("Test Score")
    plt.tight_layout()
    plt.savefig(images_dir / "scatterplot_study_time_vs_test_score.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="attendance_group", y="test_score", order=["Low", "Medium", "High"])
    plt.title("Test Score by Attendance Group")
    plt.xlabel("Attendance Group")
    plt.ylabel("Test Score")
    plt.tight_layout()
    plt.savefig(images_dir / "boxplot_attendance_group_vs_test_score.png")
    plt.close()

    correlation_cols = ["hours_studied", "attendance_percent", "assignments_completed", "test_score"]
    corr = df[correlation_cols].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(images_dir / "heatmap_correlation_matrix.png")
    plt.close()

    pairplot = sns.pairplot(df[correlation_cols], diag_kind="kde")
    pairplot.fig.suptitle("Pairplot of Student Performance Variables", y=1.02)
    pairplot.savefig(images_dir / "pairplot_student_performance.png")
    plt.close("all")

    plt.figure(figsize=(8, 5))
    plt.hist(df["test_score"], bins=15, edgecolor="black")
    plt.title("Distribution of Test Scores")
    plt.xlabel("Test Score")
    plt.ylabel("Frequency")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(images_dir / "histogram_test_scores.png")
    plt.close()

    avg_scores = df.groupby("gender")["test_score"].mean()

    plt.figure(figsize=(8, 5))
    plt.bar(avg_scores.index, avg_scores.values, width=0.5)
    plt.title("Average Test Score by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Average Test Score")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(images_dir / "bar_average_score_by_gender.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.violinplot(data=df, x="gender", y="test_score", hue="gender", palette="pastel", legend=False)
    plt.title("Violin Plot of Test Scores by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Test Score")
    plt.tight_layout()
    plt.savefig(images_dir / "violinplot_test_scores_by_gender.png")
    plt.close()

    point_plot = sns.catplot(data=df, x="gender", y="test_score", kind="point", height=5, aspect=1.2)
    point_plot.fig.suptitle("Point Plot of Test Scores by Gender", y=1.03)
    point_plot.savefig(images_dir / "pointplot_test_scores_by_gender.png")
    plt.close("all")

    print("Analysis complete. PNG files saved in the images folder.")


if __name__ == "__main__":
    main()