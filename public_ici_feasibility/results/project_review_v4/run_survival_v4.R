suppressPackageStartupMessages(library(survival))
root <- 'public_ici_feasibility/results/project_review_v4'
d <- read.csv(file.path(root,'bulk/GSE159067_patient_scores.csv'),check.names=FALSE)
scores <- c('AP','Cytotoxic','ECM','Activation_minus_ECM')
res <- list(); med <- list(); curve <- list(); risks <- list(); ph <- list()
for (ep in c('os','pfs')) {
  for (sc in scores) {
    a <- data.frame(time=d[[paste0(ep,' (month)')]],event=d[[paste0(ep,' (event)')]],score=d[[sc]],age10=d$age/10,late_line=d$late_line,HPV=d$HPV)
    a <- a[complete.cases(a[,c('time','event','score')]) & a$time>=0,]
    a$score <- as.numeric(scale(a$score))
    a$group <- factor(ifelse(a$score>=median(a$score),'High','Low'),levels=c('Low','High'))
    sf <- survfit(Surv(time,event)~group,data=a)
    lr <- survdiff(Surv(time,event)~group,data=a)
    tab <- summary(sf)$table
    for (gr in rownames(tab)) {
      med[[length(med)+1]] <- data.frame(endpoint=ep,module=sc,group=sub('group=','',gr),n=tab[gr,'records'],events=tab[gr,'events'],KM_median=tab[gr,'median'],KM_low=tab[gr,'0.95LCL'],KM_high=tab[gr,'0.95UCL'],logrank_p=pchisq(lr$chisq,1,lower.tail=FALSE))
    }
    ss <- summary(sf,censored=TRUE)
    curve[[length(curve)+1]] <- data.frame(endpoint=ep,module=sc,time=ss$time,survival=ss$surv,lower=ss$lower,upper=ss$upper,n_risk=ss$n.risk,n_event=ss$n.event,n_censor=ss$n.censor,group=sub('group=','',as.character(ss$strata)))
    for (gr in c('Low','High')) for (tt in c(0,6,12,24,36,48)) {
      risks[[length(risks)+1]] <- data.frame(endpoint=ep,module=sc,group=gr,time=tt,n_risk=sum(a$group==gr & a$time>=tt))
    }
    for (adj in c('unadjusted','age_line','age_line_HPV_complete_cases')) {
      form <- switch(adj,unadjusted=Surv(time,event)~score,age_line=Surv(time,event)~score+age10+late_line,age_line_HPV_complete_cases=Surv(time,event)~score+age10+late_line+HPV)
      fit <- coxph(form,data=a,ties='efron',x=TRUE)
      ss <- summary(fit)
      res[[length(res)+1]] <- data.frame(endpoint=ep,module=sc,adjustment=adj,n=fit$n,events=fit$nevent,HR=ss$conf.int['score','exp(coef)'],ci_low=ss$conf.int['score','lower .95'],ci_high=ss$conf.int['score','upper .95'],p=ss$coefficients['score','Pr(>|z|)'])
      z <- cox.zph(fit)
      ph[[length(ph)+1]] <- data.frame(endpoint=ep,module=sc,adjustment=adj,term=rownames(z$table),chisq=z$table[,'chisq'],df=z$table[,'df'],p=z$table[,'p'])
    }
    fit <- coxph(Surv(time,event)~score+age10+late_line+tt(age10),data=a,ties='efron',tt=function(x,t,...)x*log1p(t))
    ss <- summary(fit)
    res[[length(res)+1]] <- data.frame(endpoint=ep,module=sc,adjustment='age_time_varying_line',n=fit$n,events=fit$nevent,HR=ss$conf.int['score','exp(coef)'],ci_low=ss$conf.int['score','lower .95'],ci_high=ss$conf.int['score','upper .95'],p=ss$coefficients['score','Pr(>|z|)'])
  }
}
rr <- do.call(rbind,res); rr$fdr <- ave(rr$p,interaction(rr$endpoint,rr$adjustment),FUN=function(p)p.adjust(p,'BH'))
write.csv(rr,file.path(root,'bulk/GSE159067_continuous_cox.csv'),row.names=FALSE)
write.csv(do.call(rbind,med),file.path(root,'bulk/GSE159067_KM_medians.csv'),row.names=FALSE)
write.csv(do.call(rbind,curve),file.path(root,'bulk/GSE159067_KM_curve_data.csv'),row.names=FALSE)
write.csv(do.call(rbind,risks),file.path(root,'bulk/GSE159067_risk_tables.csv'),row.names=FALSE)
write.csv(do.call(rbind,ph),file.path(root,'bulk/GSE159067_PH_checks.csv'),row.names=FALSE)
capture.output(sessionInfo(),file=file.path(root,'bulk/R_sessionInfo.txt'))
print(rr)
print(do.call(rbind,med))
