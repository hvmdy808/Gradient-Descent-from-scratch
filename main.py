from linear_regression_gd import GDLinearRegression
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# i will use it to compare my results with sklearn's method
from sklearn.linear_model import LinearRegression

def main():
    # let's get some sample data
    df = pd.read_csv('Boston.csv')
    # NOTICE: the column named 'Unnamed: 0' should be deleted
    df = df.drop(columns='Unnamed: 0')
    # print(df)

    # determine the features and target
    features = df[['crim', 'zn', 'indus', 'chas', 'nox', 'rm', 'age', 'dis', 'rad', 'tax',
       'ptratio', 'black', 'lstat']].values
    target = df['medv'].values

    # train test split
    f_train, f_test, t_train, t_test = train_test_split(
        features,
        target,
        test_size=0.4,
        random_state=42)

    # scaling
    sc = MinMaxScaler()
    f_train = sc.fit_transform(f_train)

    regressor = GDLinearRegression()
    regressor.fit(f_train, t_train, alpha=0.01)

    gd_coef = regressor.coef_
    gd_intercept = regressor.intercept_
    gd_r2 = regressor.score(f_train, t_train)
    gd_mse = regressor.mse(t_train, regressor.predict(f_train))

    print('--------- My Gradient Descent results ---------')
    print('coef: ', gd_coef)
    print('intercept: ', gd_intercept)
    print('MSE: ', gd_mse)
    print('R2 score: ', gd_r2)

    # now let's compare our results with sklearn's result
    '''
    Note that: sklearn uses Least Square rather than gradient descent, 
    which is faster but easier to implement from scratch and that's why i implemented gradient descent instead
    '''

    model = LinearRegression()
    model.fit(f_train, t_train)

    ls_coef = model.coef_
    ls_intercept = model.intercept_
    ls_target_predict = model.predict(f_train)
    ls_r2 = model.score(f_train, t_train)
    ls_mse = sum((t_train - ls_target_predict)**2) / t_train.shape[0]

    print("--------- sklearn's Least Square results ---------")
    print('coef: ', ls_coef)
    print('intercept: ', ls_intercept)
    print('MSE: ', ls_mse)
    print('R2 score: ', ls_r2)

    print('--------- Comparisons ---------')
    print('Number of coefficients: ', len(ls_coef))
    print('How many coefficients that are their rounds equivalent: ', sum(gd_coef.round(2) == ls_coef.round(2)))
    print("Are intercepts' rounds equivalents? ", round(gd_intercept, 2) == round(ls_intercept, 2))
    print("Are mse scores' rounds equivalents? ", round(gd_mse, 2) == round(ls_mse, 2))
    print("Are R2 scores' rounds equivalents? ", round(gd_r2, 2) == round(ls_r2, 2))

    print("Thanks, and I look forward to hearing your feedback.")



# # Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()
