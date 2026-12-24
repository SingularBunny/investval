.. _glossary:

===================================
Glossary: code names and book terms
===================================

The code uses English names; the Russian translation of the book
(*Investitsionnaya otsenka*, Alpina Publisher, 2025) has its own established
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
   * - return on equity
     - ``roe``, :func:`~investval.accounting.return_on_equity`
     - рентабельность собственного капитала
     - 3, 11
   * - return on capital
     - ``roc``, :func:`~investval.accounting.return_on_capital`
     - рентабельность капитала
     - 3, 11
   * - beta (levered)
     - ``beta``, ``levered_beta``
     - коэффициент бета
     - 4, 8
   * - risk-free rate
     - ``riskfree_rate``
     - безрисковая ставка
     - 7
   * - equity risk premium
     - ``equity_risk_premium``
     - премия за риск инвестирования в акции
     - 7
   * - implied equity risk premium
     - :func:`~investval.rates.implied_equity_risk_premium`
     - подразумеваемая премия за риск
     - 7
   * - country (sovereign) risk premium
     - ``country_risk_premium``, :func:`~investval.rates.country_risk_premium_combined`
     - премия за суверенный риск
     - 7
   * - default spread
     - ``default_spread``, :func:`~investval.cost_of_capital.rating_default_spread`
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
   * - unlevered beta
     - ``unlevered_beta``, :func:`~investval.cost_of_capital.unlever_beta`
     - безрычаговый коэффициент бета
     - 8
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
   * - operating income (EBIT)
     - ``ebit``
     - операционная прибыль
     - 9
   * - net capital expenditure
     - :func:`~investval.cashflows.net_capital_expenditure`
     - чистые капитальные затраты
     - 10
   * - non-cash working capital
     - :func:`~investval.cashflows.non_cash_working_capital`
     - неденежный оборотный капитал
     - 10
   * - net operating loss (carryforward)
     - ``nol``, :func:`~investval.cashflows.taxes_with_nol`
     - чистые операционные убытки
     - 10
   * - free cash flow to the firm (FCFF)
     - :func:`~investval.cashflows.fcff`, :func:`~investval.dcf.fcff_two_stage`
     - свободные денежные потоки фирмы
     - 10, 15
   * - reinvestment rate
     - :func:`~investval.growth.reinvestment_rate`
     - коэффициент реинвестирования
     - 10, 11
   * - sales-to-capital ratio
     - ``sales_to_capital``, :func:`~investval.growth.reinvestment_from_sales_to_capital`
     - объем продаж / капитал
     - 11, 23
   * - retention ratio
     - ``retention_ratio``
     - коэффициент нераспределенной прибыли
     - 11
   * - stable growth
     - ``stable_growth``
     - стабильный рост
     - 12
   * - terminal value
     - :func:`~investval.dcf.terminal_value_stable_growth`
     - заключительная стоимость
     - 12
   * - payout ratio
     - ``payout_ratio``
     - коэффициент выплат
     - 13
   * - Gordon growth model
     - :func:`~investval.dcf.ddm_gordon`
     - модель роста Гордона
     - 13
   * - free cash flow to equity (FCFE)
     - :func:`~investval.dcf.fcfe`, :func:`~investval.dcf.fcfe_two_stage`
     - свободные денежные потоки на собственный капитал
     - 14
   * - tax benefit (of debt)
     - :func:`~investval.dcf.debt_tax_benefits`
     - выигрыш на налогах
     - 15
   * - adjusted present value (APV)
     - :func:`~investval.dcf.apv`
     - скорректированная приведенная стоимость
     - 15
   * - bankruptcy costs
     - :func:`~investval.dcf.expected_bankruptcy_cost`
     - издержки банкротства
     - 15
   * - cross holdings
     - :func:`~investval.dcf.cross_holding_value`
     - перекрестные вложения
     - 16
   * - treasury stock approach
     - :func:`~investval.dcf.value_per_share_treasury_stock`
     - подход на основе собственных акций
     - 16
   * - enterprise value
     - ``ev``, :func:`~investval.multiples.enterprise_value`
     - стоимость предприятия
     - 18
   * - price-earnings ratio (PE); PEG ratio
     - :func:`~investval.multiples.pe_two_stage`, :func:`~investval.multiples.peg_ratio`
     - мультипликатор «цена / прибыль»; мультипликатор PEG
     - 18
   * - price-to-book ratio (PBV)
     - :func:`~investval.multiples.pbv_two_stage`
     - мультипликатор «цена / балансовая стоимость»
     - 19
   * - Tobin's Q
     - :func:`~investval.multiples.tobins_q`
     - Q Тобина
     - 19
   * - price-to-sales ratio (PS)
     - :func:`~investval.multiples.ps_two_stage`
     - мультипликатор «цена / объем продаж»
     - 20
   * - value of a brand name
     - :func:`~investval.multiples.brand_value`
     - стоимость бренда
     - 20
   * - excess return
     - :func:`~investval.financial_services.excess_return_two_stage`
     - избыточная доходность
     - 21, 32
   * - probability of default / bankruptcy
     - :func:`~investval.negative_earnings.probability_of_distress_from_bond_price`
     - вероятность дефолта / банкротства
     - 22, 30
   * - venture capital method
     - :func:`~investval.young_firms.venture_capital_method`
     - метод венчурного капитала
     - 23
   * - total beta
     - :func:`~investval.private_firms.total_beta`
     - общий коэффициент бета
     - 24
   * - illiquidity discount
     - :func:`~investval.private_firms.illiquidity_discount_restricted_stock`
     - дисконт за отсутствие ликвидности
     - 24
   * - value of control
     - :func:`~investval.acquisitions.control_value`
     - стоимость контроля
     - 25
   * - synergy
     - :func:`~investval.acquisitions.synergy_value`
     - синергия
     - 25
   * - leveraged buyout (LBO)
     - :func:`~investval.acquisitions.lbo_valuation`
     - выкуп с использованием заемных средств
     - 25
   * - capitalization rate (cap rate)
     - :func:`~investval.real_estate.capitalization_rate`
     - норма капитализации
     - 26
   * - real options; option to delay
     - :func:`~investval.options.option_to_delay`
     - реальные опционы; опцион на отсрочку
     - 28
   * - equity as an option
     - :func:`~investval.options.equity_as_call`
     - собственный капитал как опцион
     - 30
   * - economic value added (EVA)
     - :func:`~investval.enhancement.eva`
     - добавленная экономическая стоимость
     - 32
   * - cash flow return on investment (CFROI)
     - :func:`~investval.enhancement.cfroi`
     - денежная рентабельность инвестиций
     - 32
   * - scenario analysis
     - :func:`~investval.probabilistic.scenario_value`
     - анализ сценариев
     - 33
   * - decision tree
     - :func:`~investval.probabilistic.decision_tree_value`
     - дерево решений
     - 33
   * - simulation
     - :func:`~investval.probabilistic.simulate`
     - имитационное моделирование
     - 33
