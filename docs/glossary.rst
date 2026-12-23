.. _glossary:

===================================
Glossary: code names and book terms
===================================

The code uses English names; the Russian translation of the book
(«Инвестиционная оценка», Альпина Паблишер, 2025) has its own established
terms. This table maps one to the other so that a reader of the
translation can find the function behind a term, and back. Russian terms
are quoted as they appear in the translation.

.. list-table::
   :header-rows: 1
   :widths: 24 22 34 8

   * - English term
     - Name in the code
     - Term in the Russian translation
     - Ch.
   * - discounted cash flow valuation
     - :mod:`investval.dcf`
     - оценка дисконтированных денежных потоков
     - 2
   * - relative valuation
     - :mod:`investval.multiples`
     - сравнительная (относительная) оценка
     - 2, 17
   * - contingent claim valuation
     - :mod:`investval.options`
     - оценка условных требований
     - 2
   * - risk-free rate
     - ``riskfree_rate``
     - безрисковая ставка
     - 7
   * - equity risk premium
     - ``equity_risk_premium``
     - премия за риск инвестирования в акции
     - 7
   * - implied equity risk premium
     - :mod:`investval.rates`
     - подразумеваемая премия за риск
     - 7
   * - country (sovereign) risk premium
     - ``country_risk_premium``
     - премия за суверенный риск
     - 7
   * - default spread
     - ``default_spread``
     - дефолтный спред
     - 7, 8
   * - synthetic rating
     - :func:`~investval.cost_of_capital.synthetic_rating`
     - синтетический рейтинг
     - 8
   * - interest coverage ratio
     - :func:`~investval.cost_of_capital.interest_coverage_ratio`
     - коэффициент процентного покрытия
     - 8
   * - beta (levered)
     - ``beta``, ``levered_beta``
     - коэффициент бета
     - 4, 8
   * - unlevered beta
     - ``unlevered_beta``, :func:`~investval.cost_of_capital.unlever_beta`
     - безрычаговый коэффициент бета
     - 8
   * - total beta
     - ``total_beta``
     - общий коэффициент бета
     - 24
   * - cost of equity
     - ``cost_of_equity``
     - стоимость привлечения собственного капитала
     - 8
   * - cost of capital (WACC)
     - ``cost_of_capital``, :func:`~investval.cost_of_capital.wacc`
     - стоимость привлечения капитала (средневзвешенная)
     - 8
   * - marginal tax rate
     - ``tax_rate``
     - предельная налоговая ставка
     - 8, 10
   * - tax benefit (of debt)
     - ``tax_benefit``
     - выигрыш на налогах
     - 15
   * - operating income (EBIT)
     - ``ebit``
     - операционная прибыль
     - 9
   * - net capital expenditure
     - ``capex - depreciation``
     - чистые капитальные затраты
     - 10
   * - non-cash working capital
     - ``change_in_working_capital``
     - неденежный оборотный капитал
     - 10
   * - net operating loss (carryforward)
     - ``nol``
     - чистые операционные убытки
     - 10
   * - free cash flow to the firm (FCFF)
     - ``fcff``
     - свободные денежные потоки фирмы
     - 10, 15
   * - free cash flow to equity (FCFE)
     - ``fcfe``
     - свободные денежные потоки на собственный капитал
     - 14
   * - reinvestment rate
     - ``reinvestment_rate``
     - коэффициент реинвестирования
     - 10, 11
   * - sales-to-capital ratio
     - ``sales_to_capital``
     - объем продаж / капитал
     - 11, 23
   * - payout ratio
     - ``payout_ratio``
     - коэффициент выплат
     - 13
   * - retention ratio
     - ``retention_ratio``
     - коэффициент нераспределенной прибыли
     - 11
   * - return on equity
     - ``roe``
     - рентабельность собственного капитала
     - 3, 11
   * - return on capital
     - ``roc``
     - рентабельность капитала
     - 3, 11
   * - stable growth
     - ``stable_growth``
     - стабильный рост
     - 12
   * - terminal value
     - ``terminal_value``
     - заключительная стоимость
     - 12
   * - Gordon growth model
     - ``ddm_gordon``
     - модель роста Гордона
     - 13
   * - adjusted present value (APV)
     - ``apv``
     - скорректированная приведенная стоимость
     - 15
   * - bankruptcy costs
     - ``bankruptcy_cost``
     - издержки банкротства
     - 15
   * - cross holdings
     - :mod:`investval.dcf`
     - перекрестные вложения
     - 16
   * - treasury stock approach
     - :mod:`investval.dcf`
     - подход на основе собственных акций
     - 16
   * - enterprise value
     - ``ev``
     - стоимость предприятия
     - 18
   * - excess return
     - ``excess_return``
     - избыточная доходность
     - 21, 32
   * - probability of default / bankruptcy
     - ``probability_of_default``
     - вероятность дефолта / банкротства
     - 22, 30
   * - illiquidity discount
     - ``illiquidity_discount``
     - дисконт за отсутствие ликвидности
     - 24
   * - value of control
     - :mod:`investval.acquisitions`
     - стоимость контроля
     - 25
   * - synergy
     - :mod:`investval.acquisitions`
     - синергия
     - 25
   * - real options; option to delay
     - :mod:`investval.options`
     - реальные опционы; опцион на отсрочку
     - 28
   * - economic value added (EVA)
     - ``eva``
     - добавленная экономическая стоимость
     - 32
   * - cash flow return on investment (CFROI)
     - ``cfroi``
     - денежная рентабельность инвестиций
     - 32
